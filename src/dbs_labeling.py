import sys
import os
if os.environ.get("XDG_SESSION_TYPE") == "wayland":
    os.environ.setdefault("QT_QPA_PLATFORM", "wayland")
from typing import Tuple, Dict

import numpy as np
import nibabel as nib
from PyQt5 import QtWidgets, QtCore, QtGui
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.backend_bases import MouseEvent
import matplotlib.patches as patches

from widgets import Segmentation3DWidget
from utils import load_volume, resource_path, fast_mri_slice_upsample, fast_seg_slice_upsample
from segmenting import shift_prob_map, rotate_3d_volume
import enhance

# ------------------------------------------------------------
# LabelPanel: shows label colors + selection
# ------------------------------------------------------------
class LabelPanel(QtWidgets.QWidget):
    label_selected = QtCore.pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setAlignment(QtCore.Qt.AlignTop)

        self.label_list = QtWidgets.QListWidget()
        self.label_list.itemClicked.connect(self.on_item_clicked)

        self.current_label_display = QtWidgets.QLabel("Selected Label: None")

        layout.addWidget(QtWidgets.QLabel("Labels:"))
        layout.addWidget(self.label_list)
        layout.addWidget(self.current_label_display)
        
        self.setMaximumWidth(220)

    def set_labels(self, segmentations: Dict):
        self.label_list.clear()
        for index, seg in segmentations.items():
            label_name = seg["name"]
            item = QtWidgets.QListWidgetItem(f"{index} . {label_name}")
            pix = QtGui.QPixmap(20,20)
            pix.fill(QtGui.QColor(*(int(c*255) for c in seg["color"])))
            item.setIcon(QtGui.QIcon(pix))
            item.setData(QtCore.Qt.UserRole, index)
            self.label_list.addItem(item)

    def on_item_clicked(self, item):
        label_idx = item.data(QtCore.Qt.UserRole)
        self.current_label_display.setText(f"Selected Label: {label_idx}")
        self.label_selected.emit(label_idx)


class SliceCanvas(FigureCanvas):
    """A matplotlib canvas showing a single 2D slice with a red crosshair."""
    def __init__(self, parent=None, title=""):
        self.fig = Figure(figsize=(16, 16), dpi=100)
        super().__init__(self.fig)
        self.setParent(parent)
        
        self.ax = self.fig.add_axes([0,0,1,1])  # instead of add_subplot

        self.fig.subplots_adjust(
            left=0,
            right=1,
            bottom=0,
            top=1
        )

        self.fig.patch.set_facecolor("#000000FC")
        
        self.ax.set_title(title)
        self.title = title
        self.shape = None
        self.aspect = 'auto'
        self.im = None
        self.seg = None
        self.vline = None
        self.hline = None
        self.cid_press = None
        self.cid_move = None
        self.cid_scroll = None
        self.pressed = False
        self.on_drag = None # callback (xpix, ypix, event) -> None
        self.cid_release = None
        self.on_scroll = None # callback: (step, event)

        self.is_focused = False
        self.zoom_enabled = False # controlled by ViewerApp checkbox
        self.zoom_scale = 1.0 # current zoom factor
        self.prev_drag = None  # for panning

        self.focus_rect = patches.Rectangle(
            (0, 0), 1, 1,
            linewidth=4.0,
            edgecolor=(1, 0, 0, 0.9),
            facecolor="none",
            transform=self.ax.transAxes,   # important: match axes coordinates
            zorder=1000,
            visible=False
        )
        self.ax.add_patch(self.focus_rect)

        self.brush_cursor = patches.Circle(
            (0, 0),
            radius=5,
            facecolor=(1, 0, 0, 0.25),
            edgecolor=(1, 0, 0, 0.6),
            linewidth=1.5,
            visible=False,
            zorder=999
        )
        self.ax.add_patch(self.brush_cursor)
    
    def draw_focus_border(self):
        self.focus_rect.set_visible(self.is_focused)
        self.draw_idle()

    def show_empty(self):
        if self.im is not None:
            self.im.remove()
            self.im = None
        if self.seg is not None:
            self.seg.remove()
            self.seg = None
        self.draw_idle()

    def show_slice(self, slice2d):
        if self.shape is None:
            self.shape = slice2d.shape[:2]

        if self.im is None:
            self.ax.axis('off')
            self.im = self.ax.imshow(slice2d, cmap='gray', aspect=self.aspect, origin='lower', interpolation='nearest')
        else:
            self.im.set_data(slice2d)
            self.im.set_clim(np.nanmin(slice2d), np.nanmax(slice2d))
        
    def show_segmentations(self, seg_slice2d):
        if self.seg is None:
            if seg_slice2d is not None:
                self.seg = self.ax.imshow(seg_slice2d, aspect=self.aspect, origin='lower', interpolation='nearest')
        else:
            if seg_slice2d is not None:
                self.seg.set_data(seg_slice2d)
            else:
                self.seg.remove()
                self.seg = None

        self.draw_idle()

    def set_crosshair(self, x, y):
        if self.vline is None:
            self.vline = self.ax.axvline(
                x,
                color=(1.0, 0.4, 0.4),
                alpha=0.6,
                linestyle='--',
                linewidth=0.5
            )

            self.hline = self.ax.axhline(
                y,
                color=(1.0, 0.4, 0.4),
                alpha=0.6,
                linestyle='--',
                linewidth=0.5
            )
        else:
            self.vline.set_xdata([x,x])
            self.hline.set_ydata([y,y])
        self.draw_idle()

    def enable_interaction(self):
        self.cid_press = self.mpl_connect('button_press_event', self._on_press)
        self.cid_move = self.mpl_connect('motion_notify_event', self._on_move)
        self.cid_release = self.mpl_connect('button_release_event', self._on_release)
        self.cid_scroll = self.mpl_connect('scroll_event', self._on_scroll)
        # self.cid_key_press = self.mpl_connect("key_press_event", self._on_key_press)

    def disable_interaction(self):
        if self.cid_press: self.mpl_disconnect(self.cid_press)
        if self.cid_move: self.mpl_disconnect(self.cid_move)
        self.pressed = False

    def _on_press(self, event: MouseEvent):
        if event.inaxes != self.ax:
            return
        self.pressed = True
        app = self.parent().parent()
        app.canvas_clicked(self)  # notify main app
        if not self.zoom_enabled and not app.brush_enabled and self.on_drag:
            self.on_drag(event.xdata, event.ydata)
        self.prev_drag = (event.xdata, event.ydata)  # for panning

    def _on_move(self, event: MouseEvent):
        if event.inaxes != self.ax:
            self.brush_cursor.set_visible(False)
            self.draw_idle()
            return

        app = self.parent().parent()

        if not self.pressed:
            if not app.brush_enabled:
                self.brush_cursor.set_visible(False)
                self.draw_idle()
                return

            self.brush_cursor.center = (event.xdata, event.ydata)
            self.brush_cursor.radius = app.get_brush_radius()
            self.brush_cursor.set_visible(True)
            self.draw_idle()

        else: # Mouse Drag
            if self.zoom_enabled:
                self._on_pan(event)
            elif app.brush_enabled:
                self.brush_cursor.center = (event.xdata, event.ydata)
                app.apply_brush(self, event)
            else:
                if self.on_drag:
                    self.on_drag(event.xdata, event.ydata)

    def _on_release(self, event: MouseEvent):
        self.pressed = False
        self.prev_drag = None
        app = self.parent().parent()
        if app.brush_enabled and not self.zoom_enabled:
            app.apply_brush(self, event)

    def _on_scroll(self, event: MouseEvent):
        step = 1 if event.button == 'up' else -1
        if self.zoom_enabled:
            self._on_zoom(step, event)
        else:
            if self.on_scroll is not None:
                self.on_scroll(step) # normal callback to viewer

    def _on_pan(self, event: MouseEvent):
        if self.prev_drag is None or event.xdata is None or event.ydata is None:
            return

        dx = event.xdata - self.prev_drag[0]
        dy = event.ydata - self.prev_drag[1]

        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()

        new_x0 = x0 - dx
        new_x1 = x1 - dx
        new_y0 = y0 - dy
        new_y1 = y1 - dy

        # clamp to image boundaries
        h, w = self.shape[:2]
        if new_x0 < 0:
            new_x1 -= new_x0
            new_x0 = 0
        if new_y0 < 0:
            new_y1 -= new_y0
            new_y0 = 0
        if new_x1 > w:
            diff = new_x1 - w
            new_x0 -= diff
            new_x1 = w
        if new_y1 > h:
            diff = new_y1 - h
            new_y0 -= diff
            new_y1 = h

        # apply
        self.ax.set_xlim(new_x0, new_x1)
        self.ax.set_ylim(new_y0, new_y1)
        self.prev_drag = (event.xdata, event.ydata)
        self.draw_idle()

    def _on_zoom(self, step, event: MouseEvent):
        if event.xdata is None or event.ydata is None:
            return  # ignore zooming outside the image

        # compute new scale
        factor = 1.1 if step > 0 else 1/1.1
        new_scale = np.clip(self.zoom_scale * factor, 1.0, 20.0)
        factor = new_scale / self.zoom_scale   # true zoom ratio
        self.zoom_scale = new_scale

        cx, cy = event.xdata, event.ydata
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()

        # scale limits around cursor
        new_x0 = cx - (cx - x0) / factor
        new_x1 = cx + (x1 - cx) / factor
        new_y0 = cy - (cy - y0) / factor
        new_y1 = cy + (y1 - cy) / factor

        h, w = self.shape[:2]

        if self.zoom_scale == 1.0:
            # fully zoomed out → reset entire image
            self.ax.set_xlim(0, w)
            self.ax.set_ylim(0, h)
        else:
            # only clamp when zooming out
            if step < 0:  # zoom out
                new_x0 = max(0, new_x0)
                new_y0 = max(0, new_y0)
                new_x1 = min(w, new_x1)
                new_y1 = min(h, new_y1)

            self.ax.set_xlim(new_x0, new_x1)
            self.ax.set_ylim(new_y0, new_y1)

        self.draw_idle()

    def set_brush_color(self, rgba):
        if hasattr(self, "brush_cursor"):
            self.brush_cursor.set_facecolor(rgba)
            r, g, b, _ = rgba
            self.brush_cursor.set_edgecolor((r, g, b, 0.8))
            self.draw_idle()


class ViewerApp(QtWidgets.QMainWindow):

    def __init__(self, test=False):
        super().__init__()
        self.setWindowTitle('Brain Viewer with Segmentation Tools')
        self.volume = None
        self.affine = None
        self.shape = None  # (X, Y, Z)
        self.pos = None

        self.t1_volume = None
        self.t1_affine = None
        self.t2_volume = None
        self.t2_affine = None
        self.current_modality = "T1"   # "T1" or "T2"

        self.patient_id = "000"

        self.segmentation_exists = False
        self.segmentation_opacity = 1.0
        self.thresholds = [0., 0.00001, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 0.9999, 0.999999, 0.9999999, 1.]
        self.seg_volume_rgb = None
        self.active_label = None
        self.focused_canvas = None
        self.labels = dict()
        
        self.brainmask = None
        self.second_rio_mask = None

        self.brush_enabled = False
        self.brush_color = (1.0, 0.0, 0.0, 0.25)  # default RGBA
        self.brush_radius = 1
        self.brush_mode = "paint"  # or "erase"

        self.upsample_enabled = True
        self._init_upsample_factor = 4
        self.upsample_factor = float(self._init_upsample_factor)

        self._init_toolbar()
        self._init_layout()

        if test:
            self._test_init() # initialize images

    def _init_toolbar(self):
        # ----------------------- TOP TOOL BAR -----------------------
        toolbar = QtWidgets.QToolBar("MainToolbar")
        self.addToolBar(QtCore.Qt.TopToolBarArea, toolbar)

        load_btn = QtWidgets.QAction("Load T1 NIfTI", self)
        load_btn.triggered.connect(self._load_t1_volume)
        toolbar.addAction(load_btn)

        toolbar.addSeparator()

        load_t2_btn = QtWidgets.QAction("Load T2 NIfTI", self)
        load_t2_btn.triggered.connect(self._load_t2_volume)
        toolbar.addAction(load_t2_btn)

        toolbar.addSeparator()

        self.modality_group = QtWidgets.QButtonGroup(self)
        self.t1_radio = QtWidgets.QRadioButton("T1")
        self.t2_radio = QtWidgets.QRadioButton("T2")
        self.t1_radio.setChecked(True)
        self.modality_group.addButton(self.t1_radio)
        self.modality_group.addButton(self.t2_radio)
        self.t1_radio.toggled.connect(self._change_modality)
        self.t1_radio.toggled.connect(self._reset_default_filter_values)
        self.t1_radio.setDisabled(True)
        self.t2_radio.setDisabled(True)
        toolbar.addWidget(self.t1_radio)
        toolbar.addWidget(self.t2_radio)

        toolbar.addSeparator()

        load_seg_btn = QtWidgets.QAction("Load Segmentation Files", self)
        load_seg_btn.triggered.connect(self._load_segmentations)
        toolbar.addAction(load_seg_btn)

        toolbar.addSeparator()

        save_seg_btn = QtWidgets.QAction("Save Segmentation NIfTI", self)
        save_seg_btn.triggered.connect(self._save_segmentation_nifti)
        toolbar.addAction(save_seg_btn)

        toolbar.addSeparator()

        self.seg_checkbox = QtWidgets.QCheckBox("Show Segmentation")
        self.seg_checkbox.setChecked(True)
        self.seg_checkbox.stateChanged.connect(self._toggle_seg_visibility)
        toolbar.addWidget(self.seg_checkbox)

        toolbar.addSeparator()

        self.opacity_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.opacity_slider.setMinimum(0)
        self.opacity_slider.setMaximum(100)
        self.opacity_slider.setValue(100)
        self.opacity_slider.setSingleStep(5)
        self.opacity_slider.setPageStep(5)
        self.opacity_slider.setTickPosition(QtWidgets.QSlider.TicksAbove)
        self.opacity_slider.setTickInterval(10)
        self.opacity_slider.valueChanged.connect(self._change_opacity)
        self.opacity_slider_label = QtWidgets.QLabel("Opacity of Segmentation: 100% ")
        self.opacity_slider.valueChanged.connect(lambda value: self.opacity_slider_label.setText(f"Opacity of Segmentation: {value}% "))
        toolbar.addWidget(self.opacity_slider_label)
        toolbar.addWidget(self.opacity_slider)

        toolbar.addSeparator()

        self.zoom_checkbox = QtWidgets.QCheckBox("Zoom Mode")
        self.zoom_checkbox.setChecked(False)
        self.zoom_checkbox.stateChanged.connect(self._toggle_zoom_mode_checkbox)
        toolbar.addWidget(self.zoom_checkbox)

        toolbar.addSeparator()

        reset_btn = QtWidgets.QAction("Close all files", self)
        reset_btn.triggered.connect(self._reset_volumes)
        toolbar.addAction(reset_btn)

        # Second toolbar ----------------------------
        self.addToolBarBreak()            # force new row
        toolbar2 = QtWidgets.QToolBar("SecondaryToolbar")
        self.addToolBar(QtCore.Qt.TopToolBarArea, toolbar2)

        self.filter_checkbox = QtWidgets.QCheckBox("Apply Filter ")
        self.filter_checkbox.setChecked(False)
        self.filter_checkbox.stateChanged.connect(self._toggle_filter_checkbox)
        toolbar2.addWidget(self.filter_checkbox)

        toolbar2.addSeparator()

        self.contrast_checkbox = QtWidgets.QCheckBox("Contrast: ")
        self.contrast_checkbox.setChecked(False)
        self.contrast_checkbox.stateChanged.connect(self._update_all)
        # self.contrast_checkbox.stateChanged.connect(self._reset_default_filter_values)
        toolbar2.addWidget(self.contrast_checkbox)

        self.contrast_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.contrast_slider.setMinimum(0)
        self.contrast_slider.setMaximum(50)
        self.contrast_slider.setValue(12)
        self.contrast_slider.setSingleStep(1)
        self.contrast_slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.contrast_slider.setTickInterval(1)
        self.contrast_slider.valueChanged.connect(self._on_clahe_slider_change)
        toolbar2.addWidget(QtWidgets.QLabel(""))
        toolbar2.addWidget(self.contrast_slider)

        toolbar2.addSeparator()

        self.denoise_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.denoise_slider.setMinimum(0)
        self.denoise_slider.setMaximum(100)
        self.denoise_slider.setValue(60)
        self.denoise_slider.setSingleStep(5)
        self.denoise_slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.denoise_slider.setTickInterval(1)
        self.denoise_slide_label = QtWidgets.QLabel("Denoise: 0.6  ")
        self.denoise_slider.valueChanged.connect(self._update_all)
        self.denoise_slider.valueChanged.connect(lambda value: self.denoise_slide_label.setText(f"Denoise: {value/100:.1f}  "))
        toolbar2.addWidget(self.denoise_slide_label)
        toolbar2.addWidget(self.denoise_slider)

        toolbar2.addSeparator()

        self.upsample_checkbox = QtWidgets.QCheckBox("Resolution: ")
        self.upsample_checkbox.setChecked(True)
        self.upsample_checkbox.stateChanged.connect(self._toggle_upsample_checkbox)
        toolbar2.addWidget(self.upsample_checkbox)

        self.upsample_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.upsample_slider.setMinimum(1)
        self.upsample_slider.setMaximum(6)
        self.upsample_slider.setValue(int(self.upsample_factor))
        self.upsample_slider.setSingleStep(1)
        self.upsample_slider.setMaximumWidth(300)
        self.upsample_slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.upsample_slider.setTickInterval(1)
        self.upsample_slider.valueChanged.connect(self._upsample_slider_change)
        self.upsample_slider_label = QtWidgets.QLabel(f" X {self.upsample_factor}  ")
        self.upsample_slider.valueChanged.connect(lambda value: self.upsample_slider_label.setText(f" X {self.upsample_factor}  "))
        toolbar2.addWidget(self.upsample_slider_label)
        toolbar2.addWidget(self.upsample_slider)
        
        toolbar2.addSeparator()

        self.axial_resolution_checkbox = QtWidgets.QCheckBox("Axial ")
        self.axial_resolution_checkbox.setChecked(True)
        self.axial_resolution_checkbox.stateChanged.connect(self._update_all)
        toolbar2.addWidget(self.axial_resolution_checkbox)

        self.coronal_resolution_checkbox = QtWidgets.QCheckBox("Coronal ")
        self.coronal_resolution_checkbox.setChecked(True)
        self.coronal_resolution_checkbox.stateChanged.connect(self._update_all)
        toolbar2.addWidget(self.coronal_resolution_checkbox)

        self.sagittal_resolution_checkbox = QtWidgets.QCheckBox("Sagittal ")
        self.sagittal_resolution_checkbox.setChecked(True)
        self.sagittal_resolution_checkbox.stateChanged.connect(self._update_all)
        toolbar2.addWidget(self.sagittal_resolution_checkbox)

        # Third toolbar ----------------------------
        toolbar3 = QtWidgets.QToolBar("Brush Tools", self)
        self.addToolBarBreak()
        self.addToolBar(QtCore.Qt.TopToolBarArea, toolbar3)

        self.brush_checkbox = QtWidgets.QCheckBox("Brush")
        self.brush_checkbox.toggled.connect(self._toggle_brush)
        toolbar3.addWidget(self.brush_checkbox)

        toolbar3.addSeparator()

        self.brush_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.brush_slider.setMaximumWidth(200)
        self.brush_slider.setRange(1, 9)
        self.brush_slider.setValue(self.brush_radius)
        self.brush_slider.setTickPosition(QtWidgets.QSlider.TicksBothSides)
        self.brush_slider.setTickInterval(1)
        self.brush_slider.valueChanged.connect(self._set_brush_radius)
        self.brush_slider_label = QtWidgets.QLabel(f"Size: {self.brush_radius:2d}  ")
        self.brush_slider.valueChanged.connect(lambda value: self.brush_slider_label.setText(f"Size: {value:2d}  "))
        toolbar3.addWidget(self.brush_slider_label)
        toolbar3.addWidget(self.brush_slider)

        toolbar3.addSeparator()

        self.brush_radio = QtWidgets.QRadioButton("Paint")
        self.erase_radio = QtWidgets.QRadioButton("Erase")
        self.brush_radio.setChecked(True)

        self.brush_radio.toggled.connect(lambda: self._set_brush_mode("paint"))
        self.erase_radio.toggled.connect(lambda: self._set_brush_mode("erase"))

        toolbar3.addWidget(self.brush_radio)
        toolbar3.addWidget(self.erase_radio)

    def _init_layout(self):
        icon_path = resource_path("resources/icons/app_icon.png")
        self.setWindowIcon(QtGui.QIcon(str(icon_path)))

        # ----------------------- MAIN WIDGET and layout -----------------------
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)

        # ---------------- Left panel (labels) ----------------------
        self.label_panel = LabelPanel()
        self.label_panel.label_selected.connect(self._on_label_selected)
        layout.addWidget(self.label_panel)

        # ---------------- 2D views container ---------------------
        self.grid_layout = QtWidgets.QGridLayout()
        layout.addLayout(self.grid_layout)

        # ---------- Sliders for each orientation ----------
        self.axial_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.axial_slider.valueChanged.connect(self._slider_axial)

        self.coronal_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.coronal_slider.valueChanged.connect(self._slider_coronal)

        self.sagittal_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sagittal_slider.valueChanged.connect(self._slider_sagittal)

        self.axial_label = QtWidgets.QLabel("0")
        self.coronal_label = QtWidgets.QLabel("0")
        self.sagittal_label = QtWidgets.QLabel("0")

        self.axial_max_btn = QtWidgets.QPushButton("⤢")
        self.coronal_max_btn = QtWidgets.QPushButton("⤢")
        self.sagittal_max_btn = QtWidgets.QPushButton("⤢")

        self.axial_max_btn.clicked.connect(lambda: self._toggle_maximize("axial"))
        self.coronal_max_btn.clicked.connect(lambda: self._toggle_maximize("coronal"))
        self.sagittal_max_btn.clicked.connect(lambda: self._toggle_maximize("sagittal"))

        self.maximized_view = None

        # Matplotlib canvases
        self.axial_canvas = SliceCanvas(self, title="axial",)
        self.coronal_canvas = SliceCanvas(self, title="coronal",)
        self.sagittal_canvas = SliceCanvas(self, title="sagittal",)
        self.viewer_3d = Segmentation3DWidget(self)

        for c in (self.axial_canvas, self.coronal_canvas, self.sagittal_canvas):
            c.enable_interaction()  

        self.axial_canvas.on_drag = self._on_axial_drag
        self.coronal_canvas.on_drag = self._on_coronal_drag
        self.sagittal_canvas.on_drag = self._on_sagittal_drag

        self.axial_canvas.on_scroll = self._on_axial_scroll
        self.coronal_canvas.on_scroll = self._on_coronal_scroll
        self.sagittal_canvas.on_scroll = self._on_sagittal_scroll

        QtWidgets.QApplication.instance().installEventFilter(self)

        # ----------- layout with label + slider + maximize button -----------
        self._rebuild_grid_layout()

        self.move(100, 100)
        self.showMaximized()

        # status bar text
        self.status = self.statusBar()
        self._update_status()
    
    # ---------------- Status bar update ----------------
    def _update_status(self):
        if self.pos is not None:
            message = f"position (x,y,z): {self.pos[0]}, {self.pos[1]}, {self.pos[2]}    "
            message += f"resolution: {self.shape[0] * self.upsample_factor:.0f}, {self.shape[1] * self.upsample_factor:.0f}, {self.shape[2] * self.upsample_factor:.0f}"
            if self.active_label is not None:
                message += f"    selected label's scale threshold: {1 - self.thresholds[self.labels[self.active_label]["threshold"]]}"
            self.status.showMessage(message)

    # ---------------- Visual Filters Toolbar callbaccks -----------
    def _reset_default_filter_values(self):
        if self.current_modality == "T1":
            self.contrast_slider.setValue(20)
            self.denoise_slider.setValue(40)
        else:
            self.contrast_slider.setValue(15)
            self.denoise_slider.setValue(60)

    def _on_clahe_slider_change(self, value):
        self._update_2d_slices()

    # ---------------- 2D slices ----------------
    def _apply_roi_filter(self, slice2d, roi_mask):
        denoise_value = self.denoise_slider.value() / 100
        slice2d = enhance.roi_denoise(slice2d, roi_mask, sigma=denoise_value)
        if self.current_modality == "T1":
            contrast_value = self.contrast_slider.value()
            slice2d = enhance.roi_window_tighten(slice2d, roi_mask, low_pct=contrast_value, high_pct=100 - contrast_value)
            # slice2d = enhance.roi_clahe(slice2d, roi_mask, kernel_size=16, clip_limit=0.01, blend=0.3)
            # slice2d = enhance.roi_dog_enhance(slice2d, roi_mask, sigma_low=0.6, sigma_high=1.2, amount=0.25)
        else:
            contrast_value = self.contrast_slider.value() / 1000
            slice2d = enhance.roi_clahe_fast(slice2d, roi_mask, kernel_size=24, clip_limit=contrast_value, blend=0.5)
            # slice2d = enhance.roi_window_tighten(slice2d, roi_mask, low_pct=1, high_pct=99)
        return slice2d

    def _make_seg_overlay(self, seg2d: np.typing.NDArray) -> np.typing.NDArray:
        """Given a seg2d RGBA slice, apply opacity and return overlay."""
        # overlay = np.transpose(seg2d, (1, 0))
        return np.fliplr(seg2d.T)
    
    def _get_axial(self) -> np.ndarray:
        slice2d = self.volume[:, :, self.pos[2]]
        slice2d = np.fliplr(slice2d.T)  # transpose for correct orientation

        if self.contrast_checkbox.isChecked() and self.filter_checkbox.isChecked():
            roi_mask = self.second_roi_mask[:, :, self.pos[2]]
            if not np.all(roi_mask==False):
                roi_mask = np.fliplr(roi_mask.T)
                slice2d = self._apply_roi_filter(slice2d, roi_mask)

        if self.upsample_enabled and self.axial_resolution_checkbox.isChecked():
            slice2d = fast_mri_slice_upsample(slice2d, self.upsample_factor)

        return slice2d

    def _get_coronal(self) -> np.ndarray:
        slice2d = self.volume[:, self.pos[1], :]
        slice2d = np.fliplr(slice2d.T)  # transpose for correct orientation
        
        if self.contrast_checkbox.isChecked() and self.filter_checkbox.isChecked():
            roi_mask = self.second_roi_mask[:, self.pos[1], :]
            if not np.all(roi_mask==False):
                roi_mask = np.fliplr(roi_mask.T)
                slice2d = self._apply_roi_filter(slice2d, roi_mask)

        if self.upsample_enabled and self.coronal_resolution_checkbox.isChecked():
            slice2d = fast_mri_slice_upsample(slice2d, self.upsample_factor)

        return slice2d

    def _get_sagittal(self) -> np.ndarray:
        slice2d = self.volume[self.pos[0], :, :]
        slice2d = np.fliplr(slice2d.T)  # transpose for correct orientation
        
        if self.contrast_checkbox.isChecked() and self.filter_checkbox.isChecked():
            roi_mask = self.second_roi_mask[self.pos[0], :, :]
            if not np.all(roi_mask==False):
                roi_mask = np.fliplr(roi_mask.T)
                slice2d = self._apply_roi_filter(slice2d, roi_mask)

        if self.upsample_enabled and self.sagittal_resolution_checkbox.isChecked():
            slice2d = fast_mri_slice_upsample(slice2d, self.upsample_factor)

        return slice2d

    def _get_axial_segmentation(self) -> np.ndarray:
        if self.segmentation_exists:
            slice2d = self._make_seg_overlay(self.seg_volume_rgb[:, :, self.pos[2]])
            seg_slice2d = np.zeros((*slice2d.shape, 4), dtype=np.float64)
            for idx, label in self.labels.items():
                seg_slice2d[slice2d == idx] = label["color"]
            seg_slice2d[..., 3] *= self.segmentation_opacity # Alpha
            if self.upsample_enabled and self.axial_resolution_checkbox.isChecked():
                seg_slice2d = fast_seg_slice_upsample(seg_slice2d, self.upsample_factor)
        else:
            seg_slice2d = None
        return seg_slice2d
    
    def _get_coronal_segmentation(self) -> np.ndarray:
        if self.segmentation_exists:
            slice2d = self._make_seg_overlay(self.seg_volume_rgb[:, self.pos[1], :])
            seg_slice2d = np.zeros((*slice2d.shape, 4), dtype=np.float64)
            for idx, label in self.labels.items():
                seg_slice2d[slice2d == idx] = label["color"]
            seg_slice2d[..., 3] *= self.segmentation_opacity # Alpha
            if self.upsample_enabled and self.coronal_resolution_checkbox.isChecked():
                seg_slice2d = fast_seg_slice_upsample(seg_slice2d, self.upsample_factor)
        else:
            seg_slice2d = None
        return seg_slice2d
    
    def _get_sagittal_segmentation(self) -> np.ndarray:
        if self.segmentation_exists:
            slice2d = self._make_seg_overlay(self.seg_volume_rgb[self.pos[0], :, :])
            seg_slice2d = np.zeros((*slice2d.shape, 4), dtype=np.float64)
            for idx, label in self.labels.items():
                seg_slice2d[slice2d == idx] = label["color"]
            seg_slice2d[..., 3] *= self.segmentation_opacity # Alpha
            if self.upsample_enabled and self.sagittal_resolution_checkbox.isChecked():
                seg_slice2d = fast_seg_slice_upsample(seg_slice2d, self.upsample_factor)
        else:
            seg_slice2d = None
        return seg_slice2d
    
    def _voxel_to_display(self, v):
        return (v + 0.5) * self._init_upsample_factor

# ---------------- construction of segmentation rgb volume -------------------------
    def _construct_seg_rgb_volume(self,):
        h, w, d = self.volume.shape
        self.seg_volume_rgb = np.zeros((h, w, d), dtype=np.float64)
        for label_idx, label in reversed(self.labels.items()):
            mask = (label["prob_map"] > self.thresholds[label["threshold"]])
            for axis in range(3):
                rotation_angle = label["rotation"][axis] % 360
                if rotation_angle != 0:
                    mask = rotate_3d_volume(
                        mask, 
                        rotation_angle,
                        axis=axis,
                        order=0,
                        dtype=np.bool
                    )
            self.seg_volume_rgb[mask] = label_idx

    # ---------------- Update Canvases -----------------------
    def _update_2d_slices(self):
        self.axial_canvas.show_slice(self._get_axial())
        self.coronal_canvas.show_slice(self._get_coronal())
        self.sagittal_canvas.show_slice(self._get_sagittal())

    def _update_2d_segmentations(self):
        self.axial_canvas.show_segmentations(self._get_axial_segmentation())
        self.coronal_canvas.show_segmentations(self._get_coronal_segmentation())
        self.sagittal_canvas.show_segmentations(self._get_sagittal_segmentation())
        self._update_3d_viewer()

    def _update_crosshairs(self):
        self.axial_canvas.set_crosshair(
            self._voxel_to_display(self.shape[0] - 1 - self.pos[0]),
            self._voxel_to_display(self.pos[1])
        )

        self.coronal_canvas.set_crosshair(
            self._voxel_to_display(self.shape[0] - 1 - self.pos[0]),
            self._voxel_to_display(self.pos[2])
        )

        self.sagittal_canvas.set_crosshair(
            self._voxel_to_display(self.shape[1] - 1 - self.pos[1]),
            self._voxel_to_display(self.pos[2])
        )

    def _update_canvas_sliders(self):
        self.axial_slider.blockSignals(True)
        self.coronal_slider.blockSignals(True)
        self.sagittal_slider.blockSignals(True)

        self.axial_slider.setValue(self.pos[2])
        self.coronal_slider.setValue(self.pos[1])
        self.sagittal_slider.setValue(self.pos[0])

        self.axial_slider.blockSignals(False)
        self.coronal_slider.blockSignals(False)
        self.sagittal_slider.blockSignals(False)

        self.axial_label.setText(str(self.pos[2] + 1))
        self.coronal_label.setText(str(self.pos[1] + 1))
        self.sagittal_label.setText(str(self.pos[0] + 1))

    def _update_3d_viewer(self):
        if self.segmentation_exists:
            self.viewer_3d.set_segmentation(self.seg_volume_rgb, self.affine, self.labels, self.segmentation_opacity)

    def _update_all(self):
        # update 2D images
        self._update_2d_slices()

        # update 2D segmentations
        self._update_2d_segmentations()
        
        # update crosshairs: compute pixel coords for each canvas
        self._update_crosshairs()

        # update 3D marker
        self._update_status()

        # sync sliders with pos[]
        self._update_canvas_sliders()

        # update 3D viewer
        self._update_3d_viewer()

    # ---------------- Canvas click handling ----------------
    def canvas_clicked(self, canvas):
        for c in [self.axial_canvas, self.sagittal_canvas, self.coronal_canvas]:
            c.is_focused = (c is canvas)
            c.draw_focus_border()
        self.focused_canvas = canvas

    def _display_to_voxel(self, xpix: float, ypix: float) -> Tuple[int, int]:
        x = int((xpix - 0.5) / self._init_upsample_factor)
        y = int((ypix - 0.5) / self._init_upsample_factor)
        return x, y
    
    # ---------------- Drag callbacks ----------------
    def _on_axial_drag(self, xpix: float, ypix: float):
        x, y = self._display_to_voxel(xpix, ypix)
        self.pos[0] = np.clip(self.shape[0] - 1 - x, 0, self.shape[0] - 1)
        self.pos[1] = np.clip(y, 0, self.shape[1] - 1)
        self._update_all()

    def _on_coronal_drag(self, xpix: float, ypix: float):
        x, y = self._display_to_voxel(xpix, ypix)
        self.pos[0] = np.clip(self.shape[0] - 1 - x, 0, self.shape[0] - 1)
        self.pos[2] = np.clip(y, 0, self.shape[2] - 1)
        self._update_all()

    def _on_sagittal_drag(self, xpix: float, ypix: float):
        x, y = self._display_to_voxel(xpix, ypix)
        self.pos[1] = np.clip(self.shape[1] - 1 - x, 0, self.shape[1] - 1)
        self.pos[2] = np.clip(y, 0, self.shape[2] - 1)
        self._update_all()

    # ---------------- Scroll callbacks ----------------
    def _on_axial_scroll(self, step):
        # axial = Z axis slice
        self.pos[2] = np.clip(self.pos[2] + step, 0, self.shape[2]-1)
        self._update_all()

    def _on_coronal_scroll(self, step):
        # coronal = Y axis slice
        self.pos[1] = np.clip(self.pos[1] + step, 0, self.shape[1]-1)
        self._update_all()

    def _on_sagittal_scroll(self, step):
        # sagittal = X axis slice
        self.pos[0] = np.clip(self.pos[0] + step, 0, self.shape[0]-1)
        self._update_all()

    # ---------------- Slider callbacks ----------------
    def _slider_axial(self, value):
        self.pos[2] = value
        self._update_all()

    def _slider_coronal(self, value):
        self.pos[1] = value
        self._update_all()

    def _slider_sagittal(self, value):
        self.pos[0] = value
        self._update_all()

    # ---------------- Canvases visibility ----------------
    def _clear_layout(self, layout):
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
            else:
                sublayout = item.layout()
                if sublayout is not None:
                    self._clear_layout(sublayout)

    def _rebuild_grid_layout(self):
        grid = self.grid_layout

        # 1) Remove everything
        self._clear_layout(grid)

        # 2) Re-create slider + labels + buttons
        axial_box = QtWidgets.QHBoxLayout()
        axial_box.addWidget(self.axial_label)
        axial_box.addWidget(self.axial_slider)
        axial_box.addWidget(self.axial_max_btn)
        grid.addLayout(axial_box, 0, 0)

        coronal_box = QtWidgets.QHBoxLayout()
        coronal_box.addWidget(self.coronal_label)
        coronal_box.addWidget(self.coronal_slider)
        coronal_box.addWidget(self.coronal_max_btn)
        grid.addLayout(coronal_box, 0, 1)

        sagittal_box = QtWidgets.QHBoxLayout()
        sagittal_box.addWidget(self.sagittal_label)
        sagittal_box.addWidget(self.sagittal_slider)
        sagittal_box.addWidget(self.sagittal_max_btn)
        grid.addLayout(sagittal_box, 2, 0)

        viewer_3d_box = QtWidgets.QHBoxLayout()
        grid.addLayout(viewer_3d_box, 2, 1)

        # 3) Re-add canvases
        grid.addWidget(self.axial_canvas,    1, 0)
        grid.addWidget(self.coronal_canvas,  1, 1)
        grid.addWidget(self.sagittal_canvas, 3, 0)
        grid.addWidget(self.viewer_3d,  3, 1)

        # 4) Restore good stretch factors
        grid.setRowStretch(1, 1)
        grid.setRowStretch(3, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        # 5) Update geometry
        self.updateGeometry()
        self.repaint()

    def _maximize_view(self, view):
        grid = self.grid_layout

        # 1) Clear the entire grid
        self._clear_layout(grid)

        vbox = QtWidgets.QVBoxLayout()

        # 2) Add only the selected canvas
        if view == "axial":
            row = QtWidgets.QHBoxLayout()
            row.addWidget(self.axial_label)
            row.addWidget(self.axial_slider)
            row.addWidget(self.axial_max_btn)
            vbox.addLayout(row)
            vbox.addWidget(self.axial_canvas)
        elif view == "coronal":
            row = QtWidgets.QHBoxLayout()
            row.addWidget(self.coronal_label)
            row.addWidget(self.coronal_slider)
            row.addWidget(self.coronal_max_btn)
            vbox.addLayout(row)
            vbox.addWidget(self.coronal_canvas)
        else:
            row = QtWidgets.QHBoxLayout()
            row.addWidget(self.sagittal_label)
            row.addWidget(self.sagittal_slider)
            row.addWidget(self.sagittal_max_btn)
            vbox.addLayout(row)
            vbox.addWidget(self.sagittal_canvas)

        grid.addLayout(vbox, 0, 0, 4, 2)

        # Make it fill all
        grid.setRowStretch(0, 1)
        grid.setColumnStretch(0, 1)

        self.updateGeometry()

    def _toggle_maximize(self, view):
        # --- RESTORE MODE ---
        if self.maximized_view is not None:
            self.maximized_view = None
            self._rebuild_grid_layout()
            return

        # --- MAXIMIZE MODE ---
        self.maximized_view = view
        self._maximize_view(view)

    # --------------- Left Label Panel callbacks -------------------
    def _on_label_selected(self, label_idx):
        self.active_label = label_idx

        # Set brush color to match the active label (with some transparency)
        if label_idx in self.labels:
            r, g, b = self.labels[self.active_label]["color"][:3]
            active_label_color = (r, g, b, 0.25)
        else:
            active_label_color = (1.0, 0.0, 0.0, 0.25)

        for canvas in (self.axial_canvas, self.coronal_canvas, self.sagittal_canvas):
            canvas.set_brush_color(active_label_color)

    # ---------------- Key press handling ----------------
    def eventFilter(self, obj, event):
        # ---------------- Key press ----------------
        if event.type() == QtCore.QEvent.KeyPress:
            modifiers = event.modifiers()
            # CTRL → zoom mode
            if modifiers & QtCore.Qt.ControlModifier:
                self._toggle_zoom_mode(True)
            else:
                self._toggle_zoom_mode(False)

            # SHIFT → brush mode (momentary)
            if modifiers & QtCore.Qt.ShiftModifier:
                self._toggle_brush_mode(True)
            else:
                self._toggle_brush_mode(False)

            key = event.key()
            
            keymap = {
                QtCore.Qt.Key_Up: "up",
                QtCore.Qt.Key_Down: "down",
                QtCore.Qt.Key_Left: "left",
                QtCore.Qt.Key_Right: "right",
                QtCore.Qt.Key_Plus: "+",
                QtCore.Qt.Key_Equal: "+",
                QtCore.Qt.Key_Minus: "-",
                QtCore.Qt.Key_Comma: "rotate_ccw",
                QtCore.Qt.Key_Period: "rotate_cw",
            }

            if key in keymap:
                self._on_key_press(key = keymap[key])
                return True  # prevent any widget from getting this key

        # ---------------- Key release ----------------
        elif event.type() == QtCore.QEvent.KeyRelease:

            modifiers = event.modifiers()

            # CTRL released → disable zoom
            if not (modifiers & QtCore.Qt.ControlModifier):
                self._toggle_zoom_mode(False)

            # SHIFT released → disable brush
            if not (modifiers & QtCore.Qt.ShiftModifier):
                self._toggle_brush_mode(False)

        return super().eventFilter(obj, event)
    
    def focusOutEvent(self, event):
        self._toggle_brush_mode(False)
        self._toggle_zoom_mode(False)
        super().focusOutEvent(event)

    def _on_key_press(self, key):
        if self.active_label is None:
            return
        if key == "+":
            self._resize_label_3d("+")
        elif key == "-":
            self._resize_label_3d("-")
        if self.focused_canvas is None:
            return
        if key in ["up", "down", "left", "right"]:
            self._move_label_3d(key)
        elif key == "rotate_cw":
            self._rotate_label_3d(angle_deg=-5)
        elif key == "rotate_ccw":
            self._rotate_label_3d(angle_deg=+5)
        
    # ---------------- Label manipulation in 3D ----------------
    def _move_label_3d(self, arrow_key):
        dx = dy = dz = 0
        
        if self.focused_canvas.title == "axial":
            if arrow_key == "up":    dy = +1
            if arrow_key == "down":  dy = -1
            if arrow_key == "left":  dx = +1
            if arrow_key == "right": dx = -1

        elif self.focused_canvas.title == "coronal":
            if arrow_key == "up":    dz = +1
            if arrow_key == "down":  dz = -1
            if arrow_key == "left":  dx = +1
            if arrow_key == "right": dx = -1

        elif self.focused_canvas.title == "sagittal":
            if arrow_key == "up":    dz = +1
            if arrow_key == "down":  dz = -1
            if arrow_key == "left":  dy = +1
            if arrow_key == "right": dy = -1

        prob = self.labels[self.active_label]["prob_map"]
        shifted = shift_prob_map(prob, dx, dy, dz)
        self.labels[self.active_label]["prob_map"] = shifted
        
        self._construct_seg_rgb_volume()
        self._update_2d_segmentations()

    def _resize_label_3d(self, sign):
        """
        sign = '+' expand based on probability threshold
        sign = '-' shrink based on probability threshold
        """
        threshold_idx = self.labels[self.active_label]["threshold"]
        if sign == "+":
            threshold_idx -= 1
        if sign == "-":
            threshold_idx += 1

        if threshold_idx < 0:
            threshold_idx = 0
        elif threshold_idx >= len(self.thresholds):
            threshold_idx = len(self.thresholds) - 1

        self.labels[self.active_label]["threshold"] = threshold_idx
        self._construct_seg_rgb_volume()
        self._update_2d_segmentations()
        self._update_status()

    def _rotate_label_3d(self, angle_deg=5):
        view = self.focused_canvas.title.lower()

        # Rotation axis in (X, Y, Z) array coordinates
        if view == "axial":
            axis = 2
        elif view == "coronal":
            axis = 1
        elif view == "sagittal":
            axis = 0
        else:
            raise ValueError(f"Unknown canvas view: {view}")

        self.labels[self.active_label]["rotation"][axis] += angle_deg

        self._construct_seg_rgb_volume()
        self._update_2d_segmentations()

    # ---------------- Brush Toolbar callbacks ---------------
    def _toggle_brush_mode(self, enabled):
        self.brush_enabled = enabled
        self.brush_checkbox.setChecked(enabled)

    def _toggle_brush(self, checked):
        self.brush_enabled = checked

    def _set_brush_radius(self, value):
        self.brush_radius = value

    def _set_brush_mode(self, mode):
        self.brush_mode = mode

    def get_brush_radius(self):
        return (self.brush_radius - 0.5) * self._init_upsample_factor
    
    def apply_brush(self, canvas: SliceCanvas, event: MouseEvent):
        if event.xdata is None or event.ydata is None:
            return
        if self.active_label is None:
            return
        
        # cx = int(round(event.xdata) / self._init_upsample_factor)
        # cy = int(round(event.ydata) / self._init_upsample_factor)
        cx, cy = self._display_to_voxel(event.xdata, event.ydata)
        cx += 1 # because of a half-pixel coordinate mismatch between matplotlib and the data

        self._paint_circle(canvas, cx, cy)
        self._construct_seg_rgb_volume()
        self._update_2d_segmentations()

    def _paint_circle(self, canvas, cx, cy):
        rr = self.brush_radius - 1
        yy, xx = np.ogrid[-rr:rr+1, -rr:rr+1]
        mask = xx**2 + yy**2 <= rr**2

        for dy in range(-rr, rr+1):
            for dx in range(-rr, rr+1):
                if not mask[dy+rr, dx+rr]:
                    continue

                x2 = cx + dx
                y2 = cy + dy

                if canvas is self.axial_canvas:
                    i = self.shape[0] - x2
                    j = y2
                    k = self.pos[2]

                elif canvas is self.coronal_canvas:
                    i = self.shape[0] - x2
                    j = self.pos[1]
                    k = y2

                elif canvas is self.sagittal_canvas:
                    i = self.pos[0]
                    j = self.shape[1] - x2
                    k = y2

                else:
                    continue

                if not self._in_bounds(i, j, k):
                    continue

                self._write_seg_voxel(i, j, k)

    def _in_bounds(self, i, j, k):
        return (
            0 <= i < self.shape[0] and
            0 <= j < self.shape[1] and
            0 <= k < self.shape[2]
        )

    def _write_seg_voxel(self, i, j, k):
        if self.brush_mode == "paint":
            self.labels[self.active_label]["prob_map"][i, j, k] = 1.
        else:
            self.labels[self.active_label]["prob_map"][i, j, k] = 0.

    # ---------- Selecting Main Volume showed (T1 or T2) -----------------
    def _change_modality(self):
        if self.t1_radio.isChecked():
            if self.t1_volume is not None:
                self.current_modality = "T1"
                if self.filter_checkbox.isChecked():
                    self.volume = self._apply_volume_normalization(self.t1_volume, self.brainmask, pmin=5, pmax=95)
                else:
                    self.volume = self.t1_volume
                self.affine = self.t1_affine
        else:
            if self.t2_volume is not None:
                self.current_modality = "T2"
                if self.filter_checkbox.isChecked():
                    self.volume = self._apply_volume_normalization(self.t2_volume, self.brainmask, pmin=3, pmax=97)
                else:
                    self.volume = self.t2_volume
                self.affine = self.t2_affine

        self._update_2d_slices()

    def _toggle_filter_checkbox(self, state: QtCore.Qt.CheckState):
        enabled = (state == QtCore.Qt.Checked)
        if enabled:
            if self.current_modality == "T1":
                self.volume = self._apply_volume_normalization(self.t1_volume, self.brainmask, pmin=5, pmax=95)
            else:
                self.volume = self._apply_volume_normalization(self.t2_volume, self.brainmask, pmin=3, pmax=97)
        else:
            if self.current_modality == "T1":
                self.volume = self.t1_volume
            else:
                self.volume = self.t2_volume
        self._update_2d_slices()

    def _apply_volume_normalization(self, volume: np.ndarray, brainmask: np.ndarray = None, pmin=1, pmax=99) -> np.ndarray:
        volume = volume.copy()
        if brainmask is None:
            brainmask = np.ones_like(volume, dtype=bool)
        lo, hi = enhance.compute_volume_normalization(volume, brainmask, pmin, pmax)
        clipped = enhance.apply_volume_normalization(volume, lo, hi)
        if self.current_modality == "T2":
            return clipped
        
        mean = clipped.mean()
        std = clipped.std()

        volume[brainmask == 1] = (volume[brainmask == 1] - mean) / std

        return volume

    def _toggle_upsample_checkbox(self, state):
        enabled = (state == QtCore.Qt.Checked)
        self.upsample_checkbox = enabled
        if enabled:
            self.upsample_factor = 2.
            self.upsample_slider.setValue(int(self.upsample_factor))
            self.upsample_slider.setEnabled(True)
            self.upsample_slider_label.setText(f" X {self.upsample_factor}  ")
        else:
            self.upsample_factor = 1.
            self.upsample_slider.setEnabled(False)
            self.upsample_slider_label.setText(f" X {self.upsample_factor}  ")

        self._update_2d_slices()
        self._update_2d_segmentations()
        self._update_status()

    def _upsample_slider_change(self, value):
        self.upsample_factor = float(value)
        self._update_2d_slices()
        self._update_2d_segmentations()
        self._update_status()

    # ---------------- Load volume ----------------
    def _load_t1_volume(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load NIfTI File", "", "NIfTI (*.nii *.nii.gz)"
        )
        if not path:
            return
        
        self.patient_id = os.path.basename(path).split("_")[1]

        data, aff = load_volume(path, np.float64)
        self.t1_volume = data.astype(np.float64)
        self.t1_affine = aff
        self._load_new_volume(data, aff, modality="T1")
        self.t1_radio.setChecked(True)
        self.t1_radio.setEnabled(True)
        self._update_all()

    def _load_t2_volume(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load T2 NIfTI", "", "NIfTI Files (*.nii *.nii.gz)"
        )
        if not path:
            return
        
        self.patient_id = os.path.basename(path).split("_")[1]

        data, aff = load_volume(path, np.float64)
        self.t2_volume = data.astype(np.float64)
        self.t2_affine = aff
        self._load_new_volume(data, aff, modality="T2")
        self.t2_radio.setChecked(True)
        self.t2_radio.setEnabled(True)
        self._update_all()
        
    def _load_new_volume(self, data: np.ndarray, aff: np.ndarray, modality: str = "T1"):
        self.current_modality = modality
        data = data.copy()
        aff = aff.copy()
        # If shape changes, update sliders etc
        if self.filter_checkbox.isChecked():
            self.volume = self._apply_volume_normalization(data, self.brainmask, pmin=1, pmax=99)
        else:
            self.volume = data
        self.affine = aff

        if self.t1_affine is not None and self.t2_affine is not None:
            if not np.allclose(self.t1_affine, self.t2_affine):
                print("Warning: images are not aligned in world space")

        self.shape = self.volume.shape
        self.pos = [s // 2 for s in self.shape]  # initial crosshair at center
        
        sx = np.linalg.norm(self.affine[:3,0])   # spacing along i axis (rows of data)
        sy = np.linalg.norm(self.affine[:3,1])   # spacing along j axis (cols of data)
        sz = np.linalg.norm(self.affine[:3,2])   # spacing along k axis (slice thickness)
        self.axial_canvas.aspect = sy / sx
        self.coronal_canvas.aspect = sz / sx
        self.sagittal_canvas.aspect = sz / sy

        # update slider ranges
        self.axial_slider.setRange(0, self.shape[2] - 1)
        self.coronal_slider.setRange(0, self.shape[1] - 1)
        self.sagittal_slider.setRange(0, self.shape[0] - 1)
        self.axial_slider.setValue(self.pos[2])
        self.coronal_slider.setValue(self.pos[1])
        self.sagittal_slider.setValue(self.pos[0])
        self.axial_label.setText(str(self.pos[2] + 1))
        self.coronal_label.setText(str(self.pos[1] + 1))
        self.sagittal_label.setText(str(self.pos[0] + 1))

        self.upsample_factor = float(self._init_upsample_factor)
        self.upsample_slider.setValue(self._init_upsample_factor)

    def _load_segmentations(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select Segmentation Folder",
            "",
            QtWidgets.QFileDialog.ShowDirsOnly
        )
    
        self.brainmask = load_volume(
            os.path.join(path, f"brain_mask_of_subject_{self.patient_id}.nii.gz")
        )[0].astype(np.int8)
        self.second_roi_mask = load_volume(
            os.path.join(path, f"second_subcortical_mask_of_subject_{self.patient_id}.nii.gz")
        )[0].astype(np.int8)

        rng = np.random.default_rng(0)
        structures = {
            "STN_lh": 1,
            "STN_rh": 2,
            "GPi_lh": 3,
            "GPi_rh": 4,
            "GPe_lh": 5,
            "GPe_rh": 6,
            "RN_lh": 7,
            "RN_rh": 8
        }
        
        for name, index in structures.items():
            data, _ = load_volume(
                os.path.join(path, f"{name}_prob_in_subject_{self.patient_id}.nii.gz"), np.float64)
            
            self.labels[index] = {
                "name": name,
                "prob_map": data,
                "color": np.array(tuple(rng.random(3)) + (1.0,), dtype=np.float64),
                "threshold": 10,
                "rotation" : [0, 0, 0],
            }

        self.segmentation_exists = True
        self._construct_seg_rgb_volume()
        self.label_panel.set_labels(self.labels)
        self._update_all()

    def _save_segmentation_nifti(self):
        if self.seg_volume_rgb is None:
            return
        path, x = QtWidgets.QFileDialog.getSaveFileName(self, 
                                                        "Save Segmentation", 
                                                        f"subject_{self.patient_id}_segmentation", 
                                                        "NIfTI (*.nii.gz *.nii)")
        if not path:
            return

        self._construct_seg_rgb_volume()
        segmentation = self.seg_volume_rgb.astype(np.uint8)
        img = nib.Nifti1Image(segmentation, affine=self.affine)
        nib.save(img, path)

    def _toggle_seg_visibility(self, state: QtCore.Qt.CheckState):
        if state == QtCore.Qt.Checked:
            self.segmentation_opacity = self.opacity_slider.value() / 100.0
        else:
            self.segmentation_opacity = 0.0
        self._update_2d_segmentations()

    def _change_opacity(self, value):
        self.segmentation_opacity = value / 100.0
        self._update_2d_segmentations()

    def _toggle_zoom_mode(self, is_enabled: bool):
        if is_enabled:
            self.zoom_checkbox.setChecked(True)
        else:
            self.zoom_checkbox.setChecked(False)
        for c in (self.axial_canvas, self.coronal_canvas, self.sagittal_canvas):
            c.zoom_enabled = is_enabled

    def _toggle_zoom_mode_checkbox(self, state):
        enabled = (state == QtCore.Qt.Checked)
        self._toggle_zoom_mode(enabled)

    def _reset_volumes(self):
        self.volume = None
        self.affine = None
        self.shape = None
        self.pos = None

        self.t1_volume = None
        self.t1_affine = None
        self.t2_volume = None
        self.t2_affine = None

        self.segmentation_exists = False
        self.seg_volume_rgb = None
        self.active_label = None
        self.focused_canvas = None
        self.labels = dict()
        
        self.brainmask = None
        self.second_rio_mask = None

        self.t1_radio.setDisabled(True)
        self.t2_radio.setDisabled(True)

        self.axial_canvas.show_empty()
        self.coronal_canvas.show_empty()
        self.sagittal_canvas.show_empty()
        self.upsample_factor = float(self._init_upsample_factor)

    def _test_init(self, root = "./test_nifti_files/dbs/004", patient_id = "004"):
        self.patient_id = patient_id
        data, aff = load_volume(f"{root}/subject_{patient_id}_T1_pre.nii.gz", np.float64)
        self.t1_volume = data
        self.t1_affine = aff
        self._load_new_volume(data, aff, modality="T1")
        data, aff = load_volume(f"{root}/subject_{patient_id}_T2_merged.nii.gz", np.float64)
        self.t2_volume = data
        self.t2_affine = aff
        self._load_new_volume(data, aff, modality="T2")

        self.t1_radio.setEnabled(True)
        self.t2_radio.setEnabled(True)
        self.t2_radio.setChecked(True)

        self.brainmask = load_volume(f"{root}/masks/brain_mask_of_subject_{patient_id}.nii.gz")[0].astype(np.int8)
        self.second_roi_mask = load_volume(f"{root}/masks/second_subcortical_mask_of_subject_{patient_id}.nii.gz")[0].astype(np.int8)

        rng = np.random.default_rng(0)
        structures = {
            "STN_lh": 1,
            "STN_rh": 2,
            "GPi_lh": 3,
            "GPi_rh": 4,
            "GPe_lh": 5,
            "GPe_rh": 6,
            "RN_lh": 7,
            "RN_rh": 8
        }
        
        for name, index in structures.items():
            data, _ = load_volume(
                os.path.join(f"{root}/labels/", f"{name}_prob_in_subject_{self.patient_id}.nii.gz"), np.float64)
            
            self.labels[index] = {
                "name" : name,
                "prob_map" : data,
                "color" : np.array(tuple(rng.random(3)) + (1.0,), dtype=np.float64),
                "threshold" : 10,
                "rotation" : [0, 0, 0]
            }

        self.segmentation_exists = True
        self._construct_seg_rgb_volume()
        self.label_panel.set_labels(self.labels)
        self._update_all()


def main(test = False):
    app = QtWidgets.QApplication(sys.argv)
    if test:
        print("Qt platform:", app.platformName())
    viewer = ViewerApp(test=test)
    viewer.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main(test = True)
