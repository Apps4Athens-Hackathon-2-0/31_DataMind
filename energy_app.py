# pyright: reportMissingImports=false, reportUnknownVariableType=false, reportGeneralTypeIssues=false
# energy_app_app4athens.py
#
# App4Athens – Energy AI Studio
# ==========================================================
# A visual AI toolkit for:
# - Loading Athens / grid energy data (Excel / CSV)
# - AI Forecasting (Random Forest / optional GBMs)
# - AI Anomaly Detection (IsolationForest – spikes & drops)
# - AI Clustering (daily sums or hour-of-day profiles)
#
# Design goals:
# - Looks "fancy" for non-technical users
# - Plain-language “AI insights” text on each ML tab
# - Automatically ignores provider DAY-AHEAD / FORECAST columns
#   and uses our own ML forecast on the *actual* load.
#
# ----------------------------------------------------------

import os
import sys
import glob
import numpy as np
import pandas as pd
from collections import deque
from typing import List, Tuple, Optional

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QFileDialog, QTabWidget, QGroupBox,
    QFormLayout, QSpinBox, QDoubleSpinBox, QComboBox, QMessageBox,
    QTableView, QSizePolicy, QGraphicsOpacityEffect, QPushButton
)
from PyQt5.QtCore import Qt, QAbstractTableModel, QVariant, QPropertyAnimation, QPoint

# Matplotlib (Qt) + Toolbar
import matplotlib as mpl
try:
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas  # type: ignore
    from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar  # type: ignore
except Exception:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas  # type: ignore
    from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar  # type: ignore
from matplotlib.figure import Figure

# NEW: for nicer time axes
import matplotlib.dates as mdates

from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# Optional GBMs
try:
    from xgboost import XGBRegressor  # type: ignore
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor  # type: ignore
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False


# -------- Matplotlib global purple theme --------

mpl.rcParams["figure.facecolor"] = "#14001f"
mpl.rcParams["axes.facecolor"] = "#14001f"
mpl.rcParams["axes.edgecolor"] = "#f2e7fe"
mpl.rcParams["axes.labelcolor"] = "#f2e7fe"
mpl.rcParams["text.color"] = "#f2e7fe"
mpl.rcParams["xtick.color"] = "#d0b3ff"
mpl.rcParams["ytick.color"] = "#d0b3ff"
mpl.rcParams["grid.color"] = "#3f2a5f"
mpl.rcParams["axes.grid"] = True
mpl.rcParams["grid.linestyle"] = "--"
mpl.rcParams["grid.alpha"] = 0.35
mpl.rcParams["axes.prop_cycle"] = mpl.cycler(
    color=["#8ab4ff", "#ff79c6", "#bb86fc", "#03dac6", "#ffb86c"]
)


# ---------------- Utils ----------------

def read_energy_excel(folder_path: str) -> Tuple[pd.DataFrame, str]:
    """Auto-find a Data.* inside a folder."""
    folder_path = os.path.abspath(folder_path)
    candidates: List[str] = [
        os.path.join(folder_path, "Data.xlsx"),
        os.path.join(folder_path, "Data.xslx"),  # common typo
        os.path.join(folder_path, "Data.xls"),
    ]
    candidates += glob.glob(os.path.join(folder_path, "Data.*"))
    bare = os.path.join(folder_path, "Data")
    if os.path.exists(bare):
        candidates.append(bare)

    seen, uniq = set(), []
    for p in candidates:
        if os.path.exists(p) and p not in seen:
            uniq.append(p)
            seen.add(p)

    if not uniq:
        raise FileNotFoundError(
            f"No data file found in {folder_path}. Expected one of: "
            "Data.xlsx / Data.xls / Data.csv / Data.tsv / Data.txt (or 'Data')."
        )
    return read_any_path(uniq[0])


def read_any_path(path: str) -> Tuple[pd.DataFrame, str]:
    """Read an explicit file path (xlsx/xls/csv/tsv/txt or bare)."""
    p = os.path.abspath(path)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    ext = os.path.splitext(p)[1].lower()
    try:
        if ext in (".xlsx", ".xls"):
            df = pd.read_excel(p, engine="openpyxl")
            return df, p
        elif ext in (".csv", ".tsv", ".txt"):
            try:
                df = pd.read_csv(p, sep=None, engine="python", encoding="utf-8-sig")
            except Exception:
                df = pd.read_csv(p, sep=";", encoding="utf-8-sig")
            return df, p
        else:
            try:
                df = pd.read_excel(p, engine="openpyxl")
                return df, p
            except Exception:
                try:
                    df = pd.read_csv(p, sep=None, engine="python", encoding="utf-8-sig")
                except Exception:
                    df = pd.read_csv(p, sep=";", encoding="utf-8-sig")
                return df, p
    except Exception as e:
        raise RuntimeError(f"Failed to read file: {p}\n{e}")


def _parse_interval_datetime(col: pd.Series) -> pd.Series:
    """
    Handle interval strings like:
    '01/01/2025 00:00 - 01/01/2025 01:00'
    We keep the START time as the timestamp.
    """
    s = col.astype(str).str.strip()
    # split on " - " which works both for "dd/mm/yyyy ..." and "yyyy-mm-dd ..."
    if s.str.contains(" - ").any():
        s = s.str.split(" - ", n=1, expand=True)[0]
    return pd.to_datetime(s, errors="coerce", dayfirst=True)


def normalize_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure DATETIME + CONSUMPTION, coerce types, sort, dedupe.

    IMPORTANT:
    - We try hard to pick the *actual load* column and ignore:
      columns containing FORECAST / DAYAHEAD / PREDICT, so we
      always forecast on real history, not someone else's forecast.
    - Handles interval datetime strings and typos like 'CONSUPTION'.
    """
    df = df_raw.copy()
    df = df.apply(lambda col: col.str.strip() if col.dtype == object else col)
    df.columns = [str(c).strip().upper() for c in df.columns]

    # DATETIME column guess
    if "DATETIME" not in df.columns:
        for c in list(df.columns):
            uc = c.upper()
            if "DATE" in uc or "TIME" in uc or "DATETIME" in uc:
                df.rename(columns={c: "DATETIME"}, inplace=True)
                break

    # CONSUMPTION column guess
    if "CONSUMPTION" not in df.columns:
        # 1) Prefer columns that look like ACTUAL load and are NOT forecast
        candidates = []
        for c in list(df.columns):
            uc = c.upper()
            # widened patterns to catch CONSUPTION type typos (CONSU*)
            if any(k in uc for k in ["CONSUMP", "CONSUM", "CONSU", "KWH", "LOAD", "USAGE", "POWER"]):
                if not any(bad in uc for bad in ["FORECAST", "FCAST", "PREDICT", "DAYAHEAD", "DA_"]):
                    candidates.append(c)

        # If nothing found, fall back to any load-like column (even if it might be forecast)
        if not candidates:
            for c in list(df.columns):
                uc = c.upper()
                if any(k in uc for k in ["CONSUMP", "CONSUM", "CONSU", "KWH", "LOAD", "USAGE", "POWER"]):
                    candidates.append(c)

        if candidates:
            # Prefer those with ACTUAL or MEASURED in name
            def score_col(name: str) -> int:
                u = name.upper()
                score = 0
                if "ACT" in u or "ACTUAL" in u or "MEAS" in u or "REAL" in u:
                    score += 5
                if "TOTAL" in u or "TOT" in u or "SYS" in u or "SYSTEM" in u:
                    score += 2
                return score

            best = sorted(candidates, key=lambda x: score_col(x), reverse=True)[0]
            df.rename(columns={best: "CONSUMPTION"}, inplace=True)

    if "DATETIME" not in df.columns or "CONSUMPTION" not in df.columns:
        raise ValueError(
            "Expected columns for AI engine: DATETIME and CONSUMPTION.\n"
            "Tip: rename your date/time column to DATETIME and your actual load column to CONSUMPTION."
        )

    # Fix decimal comma if needed
    if df["CONSUMPTION"].dtype == object:
        df["CONSUMPTION"] = df["CONSUMPTION"].astype(str).str.replace(",", ".", regex=False)

    # NEW: robust parsing for interval strings
    df["DATETIME"] = _parse_interval_datetime(df["DATETIME"])
    df["CONSUMPTION"] = pd.to_numeric(df["CONSUMPTION"], errors="coerce")

    df = df.dropna(subset=["DATETIME", "CONSUMPTION"]).sort_values("DATETIME")
    df = df.drop_duplicates(subset=["DATETIME"])
    return df[["DATETIME", "CONSUMPTION"]].reset_index(drop=True)


def median_step(timestamps: pd.Series) -> pd.Timedelta:
    if len(timestamps) < 3:
        return pd.Timedelta(hours=1)
    deltas = timestamps.diff().dropna()
    if deltas.empty:
        return pd.Timedelta(hours=1)
    return deltas.median()


def make_features(df_ts: pd.DataFrame, lag_list: List[int]) -> pd.DataFrame:
    Xy = df_ts.copy()
    idx = Xy.index
    Xy["hour"] = idx.hour
    Xy["dow"] = idx.dayofweek
    Xy["month"] = idx.month

    for l in lag_list:
        Xy[f"lag{l}"] = Xy["CONSUMPTION"].shift(l)

    win = max(lag_list) if lag_list else 1
    Xy["roll_mean"] = Xy["CONSUMPTION"].rolling(win, min_periods=1).mean()
    Xy["roll_std"] = Xy["CONSUMPTION"].rolling(win, min_periods=1).std().fillna(0.0)

    return Xy.dropna()


def choose_lags(step: pd.Timedelta) -> List[int]:
    if step <= pd.Timedelta(minutes=20):      # ~15-min
        return [1, 4, 96]
    if step <= pd.Timedelta(hours=2):         # hourly-ish
        return [1, 24, 24 * 7]
    return [1, 7, 28]                         # daily or slower


def valid_lags_for_data(df_ts: pd.DataFrame, lags: List[int]) -> List[int]:
    n = len(df_ts)
    if n <= 1:
        return []
    return [l for l in lags if 1 <= l < n]


def export_png(canvas: 'MplCanvas', path: str) -> None:
    canvas.fig.tight_layout()
    canvas.fig.savefig(path, dpi=130)


def save_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")


def generate_synthetic_df(periods: int = 24 * 120, freq: str = "h") -> pd.DataFrame:
    """Hourly synthetic series (~120 days by default). Returns DATETIME/CONSUMPTION."""
    rng = pd.date_range("2025-01-01", periods=periods, freq=freq)
    base = 30 + 7 * np.sin(2 * np.pi * rng.hour / 24) + 3 * np.cos(2 * np.pi * rng.dayofyear / 365)
    trend = 0.005 * np.arange(len(rng))
    noise = np.random.normal(0, 1.3, size=len(rng))
    series = base + trend + noise
    return pd.DataFrame({"DATETIME": rng, "CONSUMPTION": series})


def timedelta_to_days(delta) -> float:
    """
    Convert pandas Timedelta or numpy.timedelta64 to number of days (float).
    Fallback to 0.0 if something goes wrong.
    """
    if isinstance(delta, pd.Timedelta):
        return delta.total_seconds() / 86400.0
    try:
        return float(delta / np.timedelta64(1, "D"))
    except Exception:
        return 0.0


# ---------------- Qt helpers ----------------

class PandasModel(QAbstractTableModel):
    def __init__(self, df=pd.DataFrame()):
        super().__init__()
        self._df = df

    def rowCount(self, parent=None):
        return 0 if self._df is None else len(self._df)

    def columnCount(self, parent=None):
        return 0 if self._df is None else len(self._df.columns)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or role != Qt.DisplayRole:
            return QVariant()
        val = self._df.iat[index.row(), index.column()]
        return str(val)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole or self._df is None:
            return QVariant()
        if orientation == Qt.Horizontal:
            return str(self._df.columns[section])
        return str(self._df.index[section])

    def set_dataframe(self, df: pd.DataFrame):
        self.beginResetModel()
        self._df = df
        self.endResetModel()


class AnimatedButton(QPushButton):
    """Button with simple opacity animation on hover/click."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        effect = QGraphicsOpacityEffect(self)
        effect.setOpacity(1.0)
        self.setGraphicsEffect(effect)
        self._anim = QPropertyAnimation(effect, b"opacity", self)
        self._anim.setDuration(160)

    def _animate_to(self, value: float):
        effect = self.graphicsEffect()
        if effect is None:
            return
        self._anim.stop()
        self._anim.setStartValue(effect.opacity())
        self._anim.setEndValue(value)
        self._anim.start()

    def enterEvent(self, event):
        self._animate_to(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._animate_to(0.8)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        self._animate_to(0.6)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        self._animate_to(1.0)
        super().mouseReleaseEvent(event)


class MplCanvas(FigureCanvas):
    """Matplotlib canvas with purple background, wheel zoom at cursor, left-drag pan."""
    def __init__(self, width=7, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.updateGeometry()
        # Purple background
        self.fig.patch.set_facecolor("#14001f")
        self.ax.set_facecolor("#14001f")

        # >>> NEW: pretty y-value in mouse overlay (no scientific notation)
        def _format_y(y):
            try:
                # thousands separator + 2 decimals
                return f"{y:,.2f}"
            except Exception:
                return str(y)

        self.ax.format_ydata = _format_y
        # <<< NEW

        self._is_panning = False
        self._last_pos: Optional[QPoint] = None

    # Mouse wheel zoom on canvas, centered at cursor position
    def wheelEvent(self, event):
        if self.ax is None:
            return
        angle = event.angleDelta().y()
        if angle == 0:
            return
        factor = 0.8 if angle > 0 else 1.25  # in: <1, out: >1

        x_min, x_max = self.ax.get_xlim()
        y_min, y_max = self.ax.get_ylim()
        if x_max == x_min or y_max == y_min:
            return

        # Mouse position -> data coords
        pos = event.pos()
        try:
            inv = self.ax.transData.inverted()
            xdata, ydata = inv.transform((pos.x(), pos.y()))
        except Exception:
            xdata = (x_min + x_max) / 2.0
            ydata = (y_min + y_max) / 2.0

        # Distances from focal point
        left = xdata - x_min
        right = x_max - xdata
        bottom = ydata - y_min
        top = y_max - ydata

        new_left = left * factor
        new_right = right * factor
        new_bottom = bottom * factor
        new_top = top * factor

        self.ax.set_xlim(xdata - new_left, xdata + new_right)
        self.ax.set_ylim(ydata - new_bottom, ydata + new_top)
        self.draw()

    # Left-drag pan
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._is_panning = True
            self._last_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._is_panning and self.ax is not None and self._last_pos is not None:
            dx = event.x() - self._last_pos.x()
            dy = event.y() - self._last_pos.y()
            self._last_pos = event.pos()

            try:
                inv = self.ax.transData.inverted()
                x0, y0 = inv.transform((0, 0))
                x1, y1 = inv.transform((dx, dy))
                ddx = x0 - x1
                ddy = y0 - y1
            except Exception:
                ddx = ddy = 0.0

            x_min, x_max = self.ax.get_xlim()
            y_min, y_max = self.ax.get_ylim()
            self.ax.set_xlim(x_min + ddx, x_max + ddx)
            self.ax.set_ylim(y_min + ddy, y_max + ddy)
            self.draw()

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._is_panning = False
            self._last_pos = None
            self.setCursor(Qt.ArrowCursor)
        super().mouseReleaseEvent(event)


# ---------------- Main Window ----------------

class EnergyApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("App4Athens – Energy AI Studio")
        self.resize(1280, 840)

        self.df_raw: Optional[pd.DataFrame] = None
        self.df: Optional[pd.DataFrame] = None             # normalized (DATETIME+CONSUMPTION)
        self.df_ts: Optional[pd.DataFrame] = None          # indexed original
        self.df_ready: Optional[pd.DataFrame] = None       # after resample/fill
        self.step = pd.Timedelta(hours=1)
        self.lags: List[int] = [1, 24, 168]

        # for anomaly detail
        self.anom_times: Optional[pd.Series] = None
        self.anom_values: Optional[np.ndarray] = None
               self._anom_pick_cid: Optional[int] = None

        tabs = QTabWidget()
        self.setCentralWidget(tabs)

        self.tab_data = QWidget()
        self.tab_forecast = QWidget()
        self.tab_anomaly = QWidget()
        self.tab_cluster = QWidget()

        tabs.addTab(self.tab_data, "Data")
        tabs.addTab(self.tab_forecast, "AI Forecasting")
        tabs.addTab(self.tab_anomaly, "AI Anomalies")
        tabs.addTab(self.tab_cluster, "AI Clustering")

        self.init_tab_data()
        self.init_tab_forecast()
        self.init_tab_anomaly()
        self.init_tab_cluster()

    # ----- helper: consistent, readable time axis -----
    def _style_time_axis(self, ax, index_like=None):
        """
        Use Matplotlib's ConciseDateFormatter so that:
        - zoomed into same day -> shows hours only
        - across days -> shows dates when they change
        Adds light vertical lines at midnight when data is hourly.
        """
        if index_like is None:
            return
        try:
            idx = pd.Index(index_like)
            if len(idx) < 2:
                return
            locator = mdates.AutoDateLocator(minticks=4, maxticks=12)
            formatter = mdates.ConciseDateFormatter(locator)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(formatter)
            ax.tick_params(axis="x", rotation=0)

            # Optional: midnight vertical lines if roughly hourly
            if isinstance(idx[0], pd.Timestamp):
                step = idx[1] - idx[0]
                if pd.Timedelta(minutes=30) <= step <= pd.Timedelta(hours=3):
                    midnights = [ts for ts in idx if ts.hour == 0 and ts.minute == 0]
                    for ts in midnights:
                        ax.axvline(ts, color="#3f2a5f", linestyle="--", linewidth=0.6, alpha=0.6)
        except Exception:
            # if anything goes wrong, just don't style
            pass

    # ----- generic zoom helper -----
    def zoom_axes(self, ax, factor: float, canvas: MplCanvas):
        try:
            x_min, x_max = ax.get_xlim()
            y_min, y_max = ax.get_ylim()
        except Exception:
            return
        if x_max == x_min or y_max == y_min:
            return
        x_center = (x_min + x_max) / 2.0
        y_center = (y_min + y_max) / 2.0
        new_width = (x_max - x_min) * factor
        new_height = (y_max - y_min) * factor
        ax.set_xlim(x_center - new_width / 2.0, x_center + new_width / 2.0)
        ax.set_ylim(y_center - new_height / 2.0)
        canvas.draw()

    # ----- Data Tab -----
    def init_tab_data(self):
        lay = QVBoxLayout()

        # Top row: folder + browse + load + load-file + demo + generate-xlsx
        row = QHBoxLayout()
        row.addWidget(QLabel("Folder:"))
        self.le_folder = QLineEdit(r"D:\Projects\Energy")
        row.addWidget(self.le_folder)

        btn_browse = AnimatedButton("Browse…")
        btn_browse.clicked.connect(self.on_browse)
        row.addWidget(btn_browse)

        btn_load = AnimatedButton("Load Data (Data.*)")
        btn_load.clicked.connect(self.on_load)
        row.addWidget(btn_load)

        btn_load_file = AnimatedButton("Load File…")
        btn_load_file.clicked.connect(self.on_load_file)
        row.addWidget(btn_load_file)

        btn_demo = AnimatedButton("Demo Mode (Synthetic Athens)")
        btn_demo.clicked.connect(self.on_demo)
        row.addWidget(btn_demo)

        btn_make_xlsx = AnimatedButton("Generate Data.xlsx")
        btn_make_xlsx.clicked.connect(self.on_generate_xlsx)
        row.addWidget(btn_make_xlsx)

        lay.addLayout(row)

        # Info label
        info_lbl = QLabel(
            "Tip: Use your Athens energy dataset. The AI engine expects a DATETIME column "
            "and an actual load column (e.g. TOTAL_LOAD). Forecast/Day-Ahead columns are ignored."
        )
        info_lbl.setWordWrap(True)
        lay.addWidget(info_lbl)

        # Resample & Fill controls
        cfg = QGroupBox("Resample & Fill (prepare time series for AI)")
        form = QFormLayout()

        self.cb_resample = QComboBox()
        self.cb_resample.addItems(["None", "Hourly", "Daily"])
        self.cb_agg = QComboBox()
        self.cb_agg.addItems(["mean", "sum"])
        self.cb_fill = QComboBox()
        self.cb_fill.addItems(["interpolate", "ffill", "none"])
        btn_apply_resample = AnimatedButton("Apply")
        btn_apply_resample.clicked.connect(self.apply_resample_pipeline)

        form.addRow("Frequency:", self.cb_resample)
        form.addRow("Aggregation (when up/down sampling):", self.cb_agg)
        form.addRow("Fill method:", self.cb_fill)
        form.addRow(btn_apply_resample)
        cfg.setLayout(form)

        self.table = QTableView()
        self.table_model = PandasModel(pd.DataFrame())
        self.table.setModel(self.table_model)

        # plot + toolbar + zoom buttons + export
        plot_row = QHBoxLayout()

        # Left: toolbar + canvas stacked vertically
        left_plot_layout = QVBoxLayout()
        self.canvas_data = MplCanvas()
        self.toolbar_data = NavigationToolbar(self.canvas_data, self)
        left_plot_layout.addWidget(self.toolbar_data)
        left_plot_layout.addWidget(self.canvas_data)

        left_plot_widget = QWidget()
        left_plot_widget.setLayout(left_plot_layout)
        plot_row.addWidget(left_plot_widget, stretch=1)

        # Right: zoom +/- + export
        btn_zoom_in_data = AnimatedButton("+")
        btn_zoom_out_data = AnimatedButton("-")
        btn_zoom_in_data.setToolTip("Zoom in")
        btn_zoom_out_data.setToolTip("Zoom out")
        btn_zoom_in_data.clicked.connect(
            lambda: self.zoom_axes(self.canvas_data.ax, 0.8, self.canvas_data)
        )
        btn_zoom_out_data.clicked.connect(
            lambda: self.zoom_axes(self.canvas_data.ax, 1.25, self.canvas_data)
        )

        btn_export_png = AnimatedButton("Export chart PNG")
        btn_export_png.clicked.connect(self.export_data_png)
        plot_col = QVBoxLayout()
        plot_col.addWidget(btn_zoom_in_data)
        plot_col.addWidget(btn_zoom_out_data)
        plot_col.addSpacing(10)
        plot_col.addWidget(btn_export_png)
        plot_col.addStretch(1)
        wrap = QWidget()
        wrap.setLayout(plot_col)
        plot_row.addWidget(wrap)

        lay.addWidget(cfg)
        lay.addWidget(QLabel("Preview (first 200 rows):"))
        lay.addWidget(self.table, stretch=2)
        lay.addWidget(QLabel("Time series (prepared for AI):"))
        lay.addLayout(plot_row)
        self.tab_data.setLayout(lay)

    def on_browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder", self.le_folder.text().strip())
        if folder:
            self.le_folder.setText(folder)

    def _after_load_df(self, df: pd.DataFrame, title_hint: str):
        self.df_raw = df
        self.df = normalize_dataframe(df)
        self.df_ts = self.df.set_index("DATETIME").sort_index()
        self.df_ready = self.df_ts.copy()  # default before resample
        self.step = median_step(self.df["DATETIME"])
        self.lags = choose_lags(self.step)
        self.refresh_preview_plot(title_hint)
        QMessageBox.information(
            self,
            "Data ready for AI",
            f"Loaded: {title_hint}\n"
            f"Median time step: {self.step}\n"
            f"Smart lag features: {self.lags}",
        )

    def on_load(self):
        try:
            df, path = read_energy_excel(self.le_folder.text().strip())
            self._after_load_df(df, os.path.basename(path))
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))

    def on_load_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Data File",
            self.le_folder.text().strip(),
            "Data Files (*.xlsx *.xls *.csv *.tsv *.txt);;All Files (*)",
        )
        if not path:
            return
        try:
            df, used = read_any_path(path)
            self.le_folder.setText(os.path.dirname(used))
            self._after_load_df(df, os.path.basename(used))
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))

    def on_generate_xlsx(self):
        """Create and save a dense Data.xlsx with only DATETIME/CONSUMPTION."""
        try:
            df = generate_synthetic_df(periods=24 * 180, freq="h")  # ~6 months hourly
            default_dir = self.le_folder.text().strip() or os.getcwd()
            default_path = os.path.join(default_dir, "Data.xlsx")
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Save synthetic Data.xlsx",
                default_path,
                "Excel Files (*.xlsx)",
            )
            if not path:
                return
            df.to_excel(path, index=False, engine="openpyxl")
            QMessageBox.information(
                self,
                "Saved",
                f"Created synthetic Athens-style dataset:\n{path}\nRows: {len(df):,}",
            )
            self._after_load_df(df, os.path.basename(path))
        except Exception as e:
            QMessageBox.critical(self, "Generate Error", str(e))

    def on_demo(self):
        df = generate_synthetic_df(periods=24 * 90, freq="h")  # ~90 days
        self._after_load_df(df, "Demo (synthetic Athens load)")

    def apply_resample_pipeline(self):
        if self.df_ts is None:
            QMessageBox.warning(self, "No Data", "Load data first.")
            return
        freq_choice = self.cb_resample.currentText()
        agg = self.cb_agg.currentText()
        fill = self.cb_fill.currentText()

        ser = self.df_ts["CONSUMPTION"].copy()

        if freq_choice == "None":
            ser2 = ser.copy()
        else:
            freq = "h" if freq_choice == "Hourly" else "D"
            if agg == "sum":
                ser2 = ser.resample(freq).sum()
            else:
                ser2 = ser.resample(freq).mean()

            if fill == "interpolate":
                ser2 = ser2.interpolate(limit_direction="both")
            elif fill == "ffill":
                ser2 = ser2.ffill().bfill()
            # else: leave gaps as-is and drop later

        self.df_ready = ser2.dropna().to_frame("CONSUMPTION")
        self.step = median_step(self.df_ready.index.to_series())
        self.lags = choose_lags(self.step)

        self.refresh_preview_plot(f"Resampled ({freq_choice}, {agg}, {fill})")

    def refresh_preview_plot(self, title_suffix: str):
        self.table_model.set_dataframe(self.df.head(200) if self.df is not None else pd.DataFrame())
        if self.df_ready is None:
            return
        self.canvas_data.ax.clear()
        self.canvas_data.ax.plot(self.df_ready.index, self.df_ready["CONSUMPTION"].values)
        self.canvas_data.ax.set_title(f"Consumption — {title_suffix} (median step: {self.step})")
        self.canvas_data.ax.set_xlabel("Time")
        self.canvas_data.ax.set_ylabel("Consumption")
        # NEW: nice time axis
        self._style_time_axis(self.canvas_data.ax, self.df_ready.index)
        self.canvas_data.draw()

    def export_data_png(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save PNG", "data_plot.png", "PNG Files (*.png)"
        )
        if path:
            try:
                export_png(self.canvas_data, path)
                QMessageBox.information(self, "Saved", f"Saved chart to:\n{path}")
            except Exception as e:
                QMessageBox.critical(self, "Export Error", str(e))

    # ----- Forecasting Tab -----
    def init_tab_forecast(self):
        lay = QVBoxLayout()

        cfg = QGroupBox("AI Forecast Settings")
        form = QFormLayout()

        self.spin_test_pct = QSpinBox()
        self.spin_test_pct.setRange(5, 70)
        self.spin_test_pct.setValue(20)
        self.spin_horizon = QSpinBox()
        self.spin_horizon.setRange(1, 500)
        self.spin_horizon.setValue(24)

        self.cb_model = QComboBox()
        model_opts = ["RandomForest"]
        if HAS_XGB:
            model_opts.append("XGBoost")
        if HAS_LGBM:
            model_opts.append("LightGBM")
        self.cb_model.addItems(model_opts)

        btn_run = AnimatedButton("Train AI & Forecast")
        btn_run.clicked.connect(self.on_forecast)
        btn_export_forecast = AnimatedButton("Export forecast CSV")
        btn_export_forecast.clicked.connect(self.export_forecast_csv)
        btn_export_png = AnimatedButton("Export chart PNG")
        btn_export_png.clicked.connect(self.export_forecast_png)

        form.addRow("AI model:", self.cb_model)
        form.addRow("Test size (% tail):", self.spin_test_pct)
        form.addRow("Forecast horizon (steps):", self.spin_horizon)
        form.addRow(btn_run)
        cfg.setLayout(form)

        # Plot area with toolbar
        self.canvas_forecast = MplCanvas()
        self.toolbar_forecast = NavigationToolbar(self.canvas_forecast, self)

        self.canvas_featimp = MplCanvas(width=7, height=2.8)

        lay.addWidget(cfg)

        forecast_plot_layout = QVBoxLayout()
        forecast_plot_layout.addWidget(self.toolbar_forecast)
        forecast_plot_layout.addWidget(self.canvas_forecast)
        forecast_plot_widget = QWidget()
        forecast_plot_widget.setLayout(forecast_plot_layout)
        lay.addWidget(forecast_plot_widget, stretch=2)

        lay.addWidget(QLabel("AI feature importance (what the model pays attention to):"))
        lay.addWidget(self.canvas_featimp, stretch=1)

        # Human-readable AI summary
        self.lbl_forecast_summary = QLabel(
            "AI insight: Load your data, then click “Train AI & Forecast”. "
            "The chart will show how well the AI predicts future demand compared to a simple baseline."
        )
        self.lbl_forecast_summary.setWordWrap(True)
        lay.addWidget(self.lbl_forecast_summary)

        ex_row = QHBoxLayout()
        btn_zoom_in_forecast = AnimatedButton("+")
        btn_zoom_out_forecast = AnimatedButton("-")
        btn_zoom_in_forecast.setToolTip("Zoom in (forecast)")
        btn_zoom_out_forecast.setToolTip("Zoom out (forecast)")
        btn_zoom_in_forecast.clicked.connect(
            lambda: self.zoom_axes(self.canvas_forecast.ax, 0.8, self.canvas_forecast)
        )
        btn_zoom_out_forecast.clicked.connect(
            lambda: self.zoom_axes(self.canvas_forecast.ax, 1.25, self.canvas_forecast)
        )

        btn_zoom_in_feat = AnimatedButton("+")
        btn_zoom_out_feat = AnimatedButton("-")
        btn_zoom_in_feat.setToolTip("Zoom in (feature importance)")
        btn_zoom_out_feat.setToolTip("Zoom out (feature importance)")
        btn_zoom_in_feat.clicked.connect(
            lambda: self.zoom_axes(self.canvas_featimp.ax, 0.8, self.canvas_featimp)
        )
        btn_zoom_out_feat.clicked.connect(
            lambda: self.zoom_axes(self.canvas_featimp.ax, 1.25, self.canvas_featimp)
        )

        ex_row.addStretch(1)
        ex_row.addWidget(btn_zoom_in_forecast)
        ex_row.addWidget(btn_zoom_out_forecast)
        ex_row.addSpacing(8)
        ex_row.addWidget(btn_zoom_in_feat)
        ex_row.addWidget(btn_zoom_out_feat)
        ex_row.addSpacing(16)
        ex_row.addWidget(btn_export_forecast)
        ex_row.addWidget(btn_export_png)
        lay.addLayout(ex_row)
        self.tab_forecast.setLayout(lay)

        self.last_forecast_df: Optional[pd.DataFrame] = None

    def build_model(self, model_name: str):
        if model_name == "XGBoost" and HAS_XGB:
            return XGBRegressor(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.9,
                random_state=42,
            )
        if model_name == "LightGBM" and HAS_LGBM:
            return LGBMRegressor(
                n_estimators=500,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.9,
                random_state=42,
            )
        return RandomForestRegressor(n_estimators=350, random_state=42)

    def on_forecast(self):
        if self.df_ready is None:
            QMessageBox.warning(self, "No Data", "Load data first (and apply Resample if needed).")
            return
        try:
            lags_fit = valid_lags_for_data(self.df_ready, self.lags)
            Xy = make_features(self.df_ready, lags_fit)
            n_rows = len(Xy)
            if n_rows < 10:
                QMessageBox.warning(
                    self,
                    "Not enough data",
                    f"Only {n_rows} usable rows after feature prep.\n"
                    f"Try resampling to Hourly/Daily with fill.",
                )
                return

            y = Xy["CONSUMPTION"].values
            X = Xy.drop(columns=["CONSUMPTION"]).values
            idx = Xy.index.to_numpy()

            test_pct = self.spin_test_pct.value() / 100.0
            n_test = max(1, int(n_rows * test_pct))
            n_train = n_rows - n_test
            if n_train < 1:
                n_train, n_test = max(1, n_rows - 1), 1

            X_train, y_train, idx_train = X[:n_train], y[:n_train], idx[:n_train]
            X_test, y_test, idx_test = X[n_train:], y[n_train:], idx[n_train:]

            model_name = self.cb_model.currentText()
            model = self.build_model(model_name)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # Baseline: last observation carried forward (aligned)
            naive = np.roll(y, 1)[n_train:]
            if np.isnan(naive).any() and len(y_train):
                naive = np.where(np.isnan(naive), y_train[-1], naive)

            mae = mean_absolute_error(y_test, y_pred) if len(y_test) else float("nan")
            rmse = np.sqrt(mean_squared_error(y_test, y_pred)) if len(y_test) else float("nan")
            mae_naive = mean_absolute_error(y_test, naive) if len(y_test) else float("nan")
            rmse_naive = np.sqrt(mean_squared_error(y_test, naive)) if len(y_test) else float("nan")
            r2 = r2_score(y_test, y_pred) if len(y_test) > 1 else float("nan")

            # Future forecast recursively
            horizon = self.spin_horizon.value()
            future_times, future_vals = [], []
            lags_for_forecast = lags_fit if lags_fit else [1]
            max_lag = max(lags_for_forecast)
            buffer = deque(self.df_ready["CONSUMPTION"].iloc[-max_lag:].tolist(), maxlen=max_lag)
            last_ts = self.df_ready.index[-1]
            step = self.step

            for h in range(1, horizon + 1):
                t = last_ts + step * h
                future_times.append(t)
                hour, dow, month = t.hour, t.dayofweek, t.month
                lag_values = [buffer[-l] if l <= len(buffer) else np.nan for l in lags_for_forecast]
                roll_mean = np.nanmean(lag_values) if lag_values else (float(buffer[-1]) if buffer else 0.0)
                roll_std = np.nanstd(lag_values) if lag_values else 0.0
                feat_row = (
                    [hour, dow, month]
                    + lag_values
                    + [
                        0.0 if np.isnan(roll_mean) else float(roll_mean),
                        0.0 if np.isnan(roll_std) else float(roll_std),
                    ]
                )
                y_hat = model.predict(np.array(feat_row, dtype=float).reshape(1, -1))[0]
                future_vals.append(y_hat)
                buffer.append(y_hat)

            # Plot
            self.canvas_forecast.ax.clear()
            self.canvas_forecast.ax.plot(idx_train, y_train, label="Train")
            if len(idx_test):
                self.canvas_forecast.ax.plot(idx_test, y_test, label="Test (actual)")
                self.canvas_forecast.ax.plot(idx_test, y_pred, label="Test (AI prediction)")
            if future_times:
                self.canvas_forecast.ax.plot(future_times, future_vals, label="Future forecast")
            title = (
                f"AI Forecast — MAE={mae:.2f} (baseline {mae_naive:.2f}), "
                f"RMSE={rmse:.2f} (baseline {rmse_naive:.2f}), "
                f"R2={'{:.3f}'.format(r2) if not np.isnan(r2) else 'nan'}"
            )
            self.canvas_forecast.ax.set_title(title)
            self.canvas_forecast.ax.set_xlabel("Time")
            self.canvas_forecast.ax.set_ylabel("Consumption")
            self.canvas_forecast.ax.legend()
            # NEW: styled axis (hours when zoomed to a day, dates when span increases)
            combined_idx = np.concatenate(
                [idx_train, idx_test, np.array(future_times, dtype="datetime64[ns]")]
            )
            self._style_time_axis(self.canvas_forecast.ax, combined_idx)
            self.canvas_forecast.draw()

            # Feature importances
            self.canvas_featimp.ax.clear()
            feat_names = list(Xy.drop(columns=["CONSUMPTION"]).columns)
            importances = None
            if hasattr(model, "feature_importances_"):
                importances = np.array(model.feature_importances_)
            elif hasattr(model, "coef_") and getattr(model, "coef_", None) is not None:
                importances = np.abs(np.array(model.coef_)).ravel()

            if importances is not None and len(importances) == len(feat_names):
                order = np.argsort(importances)[::-1][:10]
                self.canvas_featimp.ax.barh(
                    [feat_names[i] for i in order][::-1],
                    importances[order][::-1],
                )
                self.canvas_featimp.ax.set_title("Top feature importances")
                self.canvas_featimp.ax.set_xlabel("Importance")
            else:
                self.canvas_featimp.ax.text(
                    0.5,
                    0.5,
                    "Feature importance not available for this model.",
                    ha="center",
                    va="center",
                    transform=self.canvas_featimp.ax.transAxes,
                )
            self.canvas_featimp.draw()

            # Save for CSV export
            out_rows = []
            for t, v in zip(idx_test, y_pred):
                out_rows.append(
                    {"TIMESTAMP": pd.Timestamp(t), "KIND": "test_pred", "VALUE": float(v)}
                )
            for t, v in zip(future_times, future_vals):
                out_rows.append(
                    {"TIMESTAMP": pd.Timestamp(t), "KIND": "forecast", "VALUE": float(v)}
                )
            self.last_forecast_df = pd.DataFrame(out_rows)

            # Human-readable summary for non-technical users
            improvement_mae = (
                (mae_naive - mae) / mae_naive * 100.0
                if mae_naive > 0 and not np.isnan(mae) and not np.isnan(mae_naive)
                else 0.0
            )
            time_span_days = 0.0
            if len(idx) > 1:
                span = idx[-1] - idx[0]
                time_span_days = timedelta_to_days(span)
            horizon_hours = (step.total_seconds() * horizon) / 3600.0

            summary_parts = [
                f"• The AI model used: {model_name}.",
                f"• Trained on about {n_train} historical points (~{time_span_days:.1f} days of data)." if time_span_days > 0 else "",
                f"• It predicts the next ~{horizon_hours:.1f} hours of load." if horizon_hours > 0 else "",
            ]
            if improvement_mae > 0:
                summary_parts.append(
                    f"• Compared to a simple baseline, the AI reduces error by ~{improvement_mae:.1f}% (MAE)."
                )
            elif improvement_mae < 0:
                summary_parts.append(
                    "• On this dataset, the simple baseline performs similarly to the AI (no clear gain yet)."
                )

            self.lbl_forecast_summary.setText(
                "AI insight:\n" + "\n".join([p for p in summary_parts if p])
            )

        except Exception as e:
            QMessageBox.critical(self, "Forecast Error", str(e))

    def export_forecast_csv(self):
        if self.last_forecast_df is None or self.last_forecast_df.empty:
            QMessageBox.warning(self, "Nothing to export", "Run forecasting first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Forecast CSV", "forecast.csv", "CSV Files (*.csv)"
        )
        if path:
            try:
                save_csv(self.last_forecast_df, path)
                QMessageBox.information(self, "Saved", f"Saved CSV to:\n{path}")
            except Exception as e:
                QMessageBox.critical(self, "Export Error", str(e))

    def export_forecast_png(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save PNG", "forecast.png", "PNG Files (*.png)"
        )
        if path:
            try:
                export_png(self.canvas_forecast, path)
                QMessageBox.information(self, "Saved", f"Saved PNG to:\n{path}")
            except Exception as e:
                QMessageBox.critical(self, "Export Error", str(e))

    # ----- Anomaly Detection Tab -----
    def init_tab_anomaly(self):
        lay = QVBoxLayout()

        cfg = QGroupBox("AI Anomaly Settings (IsolationForest)")
        form = QFormLayout()

        self.dsb_contam = QDoubleSpinBox()
        self.dsb_contam.setRange(0.001, 0.5)
        self.dsb_contam.setDecimals(3)
        self.dsb_contam.setSingleStep(0.005)
        self.dsb_contam.setValue(0.03)
        btn_run = AnimatedButton("Detect anomalies")
        btn_run.clicked.connect(self.on_anomaly)
        btn_export = AnimatedButton("Export anomalies CSV")
        btn_export.clicked.connect(self.export_anoms_csv)

        form.addRow("Expected anomaly share:", self.dsb_contam)
        form.addRow(btn_run)
        cfg.setLayout(form)

        # main anomaly plot
        self.canvas_anom = MplCanvas()
        self.toolbar_anom = NavigationToolbar(self.canvas_anom, self)

        lay.addWidget(cfg)

        anom_plot_layout = QVBoxLayout()
        anom_plot_layout.addWidget(self.toolbar_anom)
        anom_plot_layout.addWidget(self.canvas_anom)
        anom_plot_widget = QWidget()
        anom_plot_widget.setLayout(anom_plot_layout)
        lay.addWidget(anom_plot_widget, stretch=2)

        # zoom buttons for main
        main_ctrl = QHBoxLayout()
        btn_zoom_in_anom = AnimatedButton("+")
        btn_zoom_out_anom = AnimatedButton("-")
        btn_zoom_in_anom.setToolTip("Zoom in (main anomalies)")
        btn_zoom_out_anom.setToolTip("Zoom out (main anomalies)")
        btn_zoom_in_anom.clicked.connect(
            lambda: self.zoom_axes(self.canvas_anom.ax, 0.8, self.canvas_anom)
        )
        btn_zoom_out_anom.clicked.connect(
            lambda: self.zoom_axes(self.canvas_anom.ax, 1.25, self.canvas_anom)
        )
        main_ctrl.addStretch(1)
        main_ctrl.addWidget(btn_zoom_in_anom)
        main_ctrl.addWidget(btn_zoom_out_anom)
        main_ctrl.addSpacing(16)
        main_ctrl.addWidget(btn_export)
        lay.addLayout(main_ctrl)

        # detail plot
        lay.addWidget(QLabel("Detail around selected anomaly (click an X above):"))
        self.canvas_anom_detail = MplCanvas(width=7, height=2.8)
        lay.addWidget(self.canvas_anom_detail, stretch=1)

        detail_ctrl = QHBoxLayout()
        btn_zoom_in_detail = AnimatedButton("+")
        btn_zoom_out_detail = AnimatedButton("-")
        btn_zoom_in_detail.setToolTip("Zoom in (detail)")
        btn_zoom_out_detail.setToolTip("Zoom out (detail)")
        btn_zoom_in_detail.clicked.connect(
            lambda: self.zoom_axes(self.canvas_anom_detail.ax, 0.8, self.canvas_anom_detail)
        )
        btn_zoom_out_detail.clicked.connect(
            lambda: self.zoom_axes(self.canvas_anom_detail.ax, 1.25, self.canvas_anom_detail)
        )
        detail_ctrl.addStretch(1)
        detail_ctrl.addWidget(btn_zoom_in_detail)
        detail_ctrl.addWidget(btn_zoom_out_detail)
        lay.addLayout(detail_ctrl)

        # Human-readable summary
        self.lbl_anom_summary = QLabel(
            "AI insight: After running detection, spikes and sudden drops in load will be highlighted in red. "
            "Click on an anomaly to zoom in around that event."
        )
        self.lbl_anom_summary.setWordWrap(True)
        lay.addWidget(self.lbl_anom_summary)

        self.tab_anomaly.setLayout(lay)

        self.last_anoms_df: Optional[pd.DataFrame] = None

    def on_anomaly(self):
        if self.df_ready is None:
            QMessageBox.warning(self, "No Data", "Load data first (and apply Resample if needed).")
            return
        try:
            lags_fit = valid_lags_for_data(self.df_ready, self.lags)
            Xy = make_features(self.df_ready, lags_fit)
            n_rows = len(Xy)
            if n_rows < 10:
                QMessageBox.warning(
                    self,
                    "Not enough data",
                    f"Only {n_rows} usable rows after feature prep.\n"
                    f"Try resampling to Hourly/Daily with fill.",
                )
                return

            y = Xy["CONSUMPTION"].values
            X = Xy.drop(columns=["CONSUMPTION"]).values
            idx = Xy.index.to_numpy()

            iso = IsolationForest(
                n_estimators=400,
                contamination=float(self.dsb_contam.value()),
                random_state=42,
            )
            preds = iso.fit_predict(X)  # -1 anomaly, 1 normal
            anom_idx = preds == -1

            self.canvas_anom.ax.clear()
            # main series in lighter blue
            self.canvas_anom.ax.plot(idx, y, label="Consumption", color="#8ab4ff")
            # anomalies: X marker, bright color, clickable
            if anom_idx.any():
                self.canvas_anom.ax.scatter(
                    idx[anom_idx],
                    y[anom_idx],
                    marker="x",
                    s=40,
                    color="#ff4b5c",  # neon-ish red/pink
                    label="AI anomaly",
                    picker=5,
                )
                # store anomaly positions for detail view
                self.anom_times = pd.to_datetime(idx[anom_idx])
                self.anom_values = y[anom_idx]
                # connect pick handler once
                if self._anom_pick_cid is None:
                    self._anom_pick_cid = self.canvas_anom.mpl_connect("pick_event", self.on_anom_pick)
            else:
                self.anom_times = None
                self.anom_values = None

            self.canvas_anom.ax.set_title("IsolationForest – AI anomaly map")
            self.canvas_anom.ax.set_xlabel("Time")
            self.canvas_anom.ax.set_ylabel("Consumption")
            self._style_time_axis(self.canvas_anom.ax, idx)
            self.canvas_anom.ax.legend()
            self.canvas_anom.draw()

            self.last_anoms_df = pd.DataFrame(
                {
                    "TIMESTAMP": pd.to_datetime(idx[anom_idx]),
                    "VALUE": y[anom_idx],
                }
            )

            # clear detail plot on rerun
            self.canvas_anom_detail.ax.clear()
            self.canvas_anom_detail.ax.set_title("Detail (click an anomaly above)")
            self.canvas_anom_detail.ax.set_xlabel("Time")
            self.canvas_anom_detail.ax.set_ylabel("Consumption")
            self.canvas_anom_detail.draw()

            # Summary for non-technical users
            total_points = len(Xy)
            total_anoms = int(anom_idx.sum())
            share = (100.0 * total_anoms / total_points) if total_points > 0 else 0.0

            time_span_days = 0.0
            if len(idx) > 1:
                span = idx[-1] - idx[0]
                time_span_days = timedelta_to_days(span)

            self.lbl_anom_summary.setText(
                "AI insight:\n"
                f"• Analysed ~{total_points} points (~{time_span_days:.1f} days of data).\n"
                f"• Detected {total_anoms} unusual moments (about {share:.2f}% of the data).\n"
                "• These can be sudden spikes or drops that may indicate operational issues, "
                "meter problems, or extraordinary events."
            )

        except Exception as e:
            QMessageBox.critical(self, "Anomaly Error", str(e))

    def on_anom_pick(self, event):
        """When user clicks an anomaly X, show local window in detail plot."""
        if self.anom_times is None or self.anom_values is None:
            return
        if not hasattr(event, "ind") or len(event.ind) == 0:
            return
        if self.df_ready is None:
            return

        idx0 = event.ind[0]
        if idx0 < 0 or idx0 >= len(self.anom_times):
            return

        t_center = pd.Timestamp(self.anom_times.iloc[idx0])

        # choose a time window around the anomaly
        if self.step < pd.Timedelta("1D"):
            half_window = self.step * 24  # about a day
        else:
            half_window = self.step * 7   # about a week

        start = t_center - half_window
        end = t_center + half_window
        df = self.df_ready
        df_win = df.loc[(df.index >= start) & (df.index <= end)]
        if df_win.empty:
            return

        self.canvas_anom_detail.ax.clear()
        self.canvas_anom_detail.ax.plot(df_win.index, df_win["CONSUMPTION"].values, color="#8ab4ff")
        # highlight the chosen anomaly
        self.canvas_anom_detail.ax.axvline(t_center, color="#ff79c6", linestyle="--", linewidth=1)
        self.canvas_anom_detail.ax.set_title(f"Detail around {t_center}")
        self.canvas_anom_detail.ax.set_xlabel("Time")
        self.canvas_anom_detail.ax.set_ylabel("Consumption")
        self._style_time_axis(self.canvas_anom_detail.ax, df_win.index)
        self.canvas_anom_detail.draw()

    def export_anoms_csv(self):
        if self.last_anoms_df is None or self.last_anoms_df.empty:
            QMessageBox.warning(self, "Nothing to export", "Run anomaly detection first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Anomalies CSV", "anomalies.csv", "CSV Files (*.csv)"
        )
        if path:
            try:
                save_csv(self.last_anoms_df, path)
                QMessageBox.information(self, "Saved", f"Saved CSV to:\n{path}")
            except Exception as e:
                QMessageBox.critical(self, "Export Error", str(e))

    # ----- Clustering Tab -----
    def init_tab_cluster(self):
        lay = QVBoxLayout()

        cfg = QGroupBox("AI Clustering (KMeans)")
        form = QFormLayout()

        self.spin_k = QSpinBox()
        self.spin_k.setRange(2, 12)
        self.spin_k.setValue(3)
        self.cb_gran = QComboBox()
        self.cb_gran.addItems(["Daily sums", "Hour-of-day profiles"])
        btn_run = AnimatedButton("Run clustering")
        btn_run.clicked.connect(self.on_cluster)

        form.addRow("K (clusters):", self.spin_k)
        form.addRow("Granularity:", self.cb_gran)
        form.addRow(btn_run)
        cfg.setLayout(form)

        self.canvas_cluster = MplCanvas()
        self.toolbar_cluster = NavigationToolbar(self.canvas_cluster, self)

        lay.addWidget(cfg)

        cluster_plot_layout = QVBoxLayout()
        cluster_plot_layout.addWidget(self.toolbar_cluster)
        cluster_plot_layout.addWidget(self.canvas_cluster)
        cluster_plot_widget = QWidget()
        cluster_plot_widget.setLayout(cluster_plot_layout)
        lay.addWidget(cluster_plot_widget, stretch=1)

        # zoom buttons row
        ctrl_row = QHBoxLayout()
        btn_zoom_in_cluster = AnimatedButton("+")
        btn_zoom_out_cluster = AnimatedButton("-")
        btn_zoom_in_cluster.setToolTip("Zoom in (clustering)")
        btn_zoom_out_cluster.setToolTip("Zoom out (clustering)")
        btn_zoom_in_cluster.clicked.connect(
            lambda: self.zoom_axes(self.canvas_cluster.ax, 0.8, self.canvas_cluster)
        )
        btn_zoom_out_cluster.clicked.connect(
            lambda: self.zoom_axes(self.canvas_cluster.ax, 1.25, self.canvas_cluster)
        )
        ctrl_row.addStretch(1)
        ctrl_row.addWidget(btn_zoom_in_cluster)
        ctrl_row.addWidget(btn_zoom_out_cluster)
        lay.addLayout(ctrl_row)

        # Human-readable summary
        self.lbl_cluster_summary = QLabel(
            "AI insight: Run clustering to see typical consumption 'patterns' "
            "(e.g. working days vs. weekends vs. special days)."
        )
        self.lbl_cluster_summary.setWordWrap(True)
        lay.addWidget(self.lbl_cluster_summary)

        self.tab_cluster.setLayout(lay)

    def on_cluster(self):
        if self.df_ready is None:
            QMessageBox.warning(self, "No Data", "Load data first (and apply Resample if needed).")
            return
        try:
            k = self.spin_k.value()
            gran = self.cb_gran.currentText()
            self.canvas_cluster.ax.clear()

            summary = ""
            if gran == "Daily sums":
                s = self.df_ready["CONSUMPTION"].resample("D").sum()
                dfX = s.to_frame("sum").dropna()
                X = dfX[["sum"]].values
                idx = dfX.index
                if len(X) < k:
                    raise ValueError("Not enough daily points for chosen K.")
                km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
                labels = km.labels_
                for ci in range(k):
                    mask = labels == ci
                    self.canvas_cluster.ax.plot(
                        idx[mask],
                        dfX["sum"].values[mask],
                        ".",
                        label=f"Cluster {ci}",
                    )
                self.canvas_cluster.ax.set_title("KMeans on daily sums")
                self.canvas_cluster.ax.set_xlabel("Date")
                self.canvas_cluster.ax.set_ylabel("Daily sum")
                self._style_time_axis(self.canvas_cluster.ax, idx)
                self.canvas_cluster.ax.legend()

                counts = np.bincount(labels, minlength=k)
                summary = "AI insight (daily sums):\n"
                for ci in range(k):
                    share = 100.0 * counts[ci] / len(labels)
                    summary += f"• Cluster {ci}: {counts[ci]} days (~{share:.1f}% of days)\n"

            else:
                if len(self.df_ready) < 48:
                    raise ValueError("Need at least 2 days of data for hour profiles.")
                tmp = self.df_ready.copy()
                tmp["date"] = tmp.index.date
                tmp["hour"] = tmp.index.hour
                prof = tmp.pivot_table(
                    index="date",
                    columns="hour",
                    values="CONSUMPTION",
                    aggfunc="mean",
                ).fillna(0.0)
                X = prof.values
                if len(prof) < k:
                    raise ValueError("Not enough daily profiles for chosen K.")
                km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
                for ci in range(k):
                    self.canvas_cluster.ax.plot(
                        range(X.shape[1]),
                        km.cluster_centers_[ci],
                        label=f"Cluster {ci} centroid",
                    )
                self.canvas_cluster.ax.set_title("KMeans centroids — hour-of-day profiles")
                self.canvas_cluster.ax.set_xlabel("Hour")
                self.canvas_cluster.ax.set_ylabel("Consumption")
                self.canvas_cluster.ax.legend()

                summary = (
                    "AI insight (hour-of-day profiles):\n"
                    "• Each curve shows a typical daily shape.\n"
                    "• Use it to understand which days behave like 'normal workdays', "
                    "'weekends', or 'special patterns'."
                )

            self.canvas_cluster.draw()
            if summary:
                self.lbl_cluster_summary.setText(summary)

        except Exception as e:
            QMessageBox.critical(self, "Clustering Error", str(e))


def main():
    app = QApplication(sys.argv)

    # Purple gradient theme (Qt stylesheet)
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QMainWindow {
            background-color: qlineargradient(
                x1:0, y1:0, x2:1, y2:1,
                stop:0 #1b0033,
                stop:1 #4b1e78
            );
            color: #f5e9ff;
        }
        QWidget {
            background-color: transparent;
            color: #f5e9ff;
            font-family: Segoe UI, Roboto, Arial;
            font-size: 9pt;
        }
        QGroupBox {
            border: 1px solid #bb86fc;
            border-radius: 6px;
            margin-top: 8px;
            background-color: rgba(10, 0, 30, 180);
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 6px;
            color: #ff79c6;
            font-weight: bold;
        }
        QLabel {
            color: #e0d3ff;
        }
        QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
            background-color: #27113d;
            border: 1px solid #bb86fc;
            border-radius: 4px;
            padding: 2px 6px;
            color: #f5e9ff;
        }
        QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
            border: 1px solid #ff79c6;
        }
        QPushButton {
            background-color: #3a194f;
            border: 1px solid #bb86fc;
            border-radius: 6px;
            padding: 4px 10px;
            color: #f5e9ff;
        }
        QPushButton:hover {
            background-color: #bb86fc;
            color: #14001f;
        }
        QPushButton:pressed {
            background-color: #ff79c6;
            color: #14001f;
        }
        QTabBar::tab {
            background: #27113d;
            color: #e0d3ff;
            padding: 6px 14px;
            margin-right: 2px;
            border-top-left-radius: 6px;
            border-top-right-radius: 6px;
        }
        QTabBar::tab:selected {
            background: #bb86fc;
            color: #14001f;
        }
        QHeaderView::section {
            background-color: #27113d;
            color: #e0d3ff;
            border: 1px solid #bb86fc;
        }
        QTableView {
            gridline-color: #3f2a5f;
            selection-background-color: #bb86fc;
            selection-color: #14001f;
            background-color: rgba(20, 0, 31, 220);
        }
    """)

    w = EnergyApp()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
