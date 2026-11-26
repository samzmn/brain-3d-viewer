import sys
import os
from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
import nibabel as nib
from PyQt5 import QtWidgets, QtCore, QtGui
from matplotlib.backend_bases import MouseEvent

from widgets import LabelPanel, SliceCanvas
from utils import load_volume, resource_path, fast_mri_slice_upsample, fast_seg_slice_upsample
import enhance


class ViewerApp(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Brain Viewer with Segmentation Tools')
        self.volume = None
        self.affine = None
        self.shape = None  # (X, Y, Z)
        self.position = None
        self.backup_volume = None

        self.focused_canvas = None

        self.segmentation_volume_rgb = None

        self.active_label = None
        self.labels: Dict[int, Dict[str, Any]] = dict()

        self.brush_enabled = False
        self.brush_color = (1.0, 0.0, 0.0, 0.25)  # default RGBA
        self.brush_radius = 10
        self.brush_mode = "paint"  # or "erase"

        self.upsample_enabled = True
        self._init_upsample_factor = 1
        self.upsample_factor = float(self._init_upsample_factor)

        self.patient_id = 0
        self.load_path: Path = Path("./")

        self._init_toolbar()
        self._init_layout()
        # self._test_init() # initialize images

    def _init_toolbar(self):
        # ----------------------- TOP TOOL BAR -----------------------
        toolbar = QtWidgets.QToolBar("MainToolbar")
        self.addToolBar(QtCore.Qt.TopToolBarArea, toolbar)

        load_btn = QtWidgets.QAction("Load Modality", self)
        load_btn.triggered.connect(self._load_Nifti_volume)
        toolbar.addAction(load_btn)

        toolbar.addSeparator()

        load_segmentation_btn = QtWidgets.QAction("Load Segmentations", self)
        load_segmentation_btn.triggered.connect(self._load_segmentation)
        load_segmentation_btn.setFont(QtGui.QFont("Arial", 9, QtGui.QFont.Bold))
        toolbar.addAction(load_segmentation_btn)

        toolbar.addSeparator()

        save_seg_btn = QtWidgets.QAction("Save Segmentations", self)
        save_seg_btn.triggered.connect(self._save_segmentation_nifti)
        save_seg_btn.setFont(QtGui.QFont("Arial", 9, QtGui.QFont.Bold))
        toolbar.addAction(save_seg_btn)

        toolbar.addSeparator()

        self.zoom_checkbox = QtWidgets.QCheckBox("Zoom Mode")
        self.zoom_checkbox.setChecked(False)
        self.zoom_checkbox.stateChanged.connect(self._toggle_zoom_mode_checkbox)
        toolbar.addWidget(self.zoom_checkbox)

        toolbar.addSeparator()

        reset_btn = QtWidgets.QAction("Close all files", self)
        reset_btn.triggered.connect(self._reset_volumes)
        toolbar.addAction(reset_btn)

        # 2nd toolbar (filters and resolution)  ---------------------------------------------------------------------------------------
        self.addToolBarBreak()            # force new row
        toolbar2 = QtWidgets.QToolBar("SecondaryToolbar")
        self.addToolBar(QtCore.Qt.TopToolBarArea, toolbar2)

        self.filter_checkbox = QtWidgets.QCheckBox("Apply Filter ")
        self.filter_checkbox.setChecked(True)
        self.filter_checkbox.stateChanged.connect(self._toggle_filter_checkbox)
        toolbar2.addWidget(self.filter_checkbox)

        toolbar2.addSeparator()

        self.upsample_checkbox = QtWidgets.QCheckBox("High Resolution: ")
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

        self.seg_checkbox = QtWidgets.QCheckBox("Show Segmentations")
        self.seg_checkbox.setChecked(True)
        self.seg_checkbox.stateChanged.connect(self._toggle_seg_visibility)
        toolbar2.addWidget(self.seg_checkbox)

        toolbar2.addSeparator()

        self.opacity_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.opacity_slider.setMinimum(0)
        self.opacity_slider.setMaximum(100)
        self.opacity_slider.setValue(20)
        self.opacity_slider.setSingleStep(5)
        self.opacity_slider.setPageStep(5)
        self.opacity_slider.setTickPosition(QtWidgets.QSlider.TicksAbove)
        self.opacity_slider.setTickInterval(10)
        self.opacity_slider.valueChanged.connect(self._change_seg_opacity)
        self.opacity_slider_label = QtWidgets.QLabel("Opacity of Segmentations: 20% ")
        self.opacity_slider.valueChanged.connect(lambda value: self.opacity_slider_label.setText(f"Opacity of Segmentation: {value}% "))
        toolbar2.addWidget(self.opacity_slider_label)
        toolbar2.addWidget(self.opacity_slider)

        # 3rd toolbar (brush tools)  ---------------------------------------------------------------------------------------
        toolbar3 = QtWidgets.QToolBar("Brush Tools", self)
        self.addToolBarBreak()
        self.addToolBar(QtCore.Qt.TopToolBarArea, toolbar3)

        self.brush_checkbox = QtWidgets.QCheckBox("Brush")
        self.brush_checkbox.toggled.connect(self._toggle_brush)
        toolbar3.addWidget(self.brush_checkbox)

        toolbar3.addSeparator()

        self.brush_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.brush_slider.setMaximumWidth(500)
        self.brush_slider.setRange(1, 50)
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
        self.label_panel.label_updated.connect(self._on_label_updated)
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
        self.axial_canvas_2 = SliceCanvas(self, title="")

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
        message = ""
        if self.patient_id != 0:
            message += f"ID: {self.patient_id}    "
        if self.position is not None:
            message += f"position (x,y,z): ({self.position[0]}, {self.position[1]}, {self.position[2]})"
            message += f" = {self.backup_volume[self.position[0], self.position[1], self.position[2]]}    "
        if self.shape is not None:
            message += f"resolution: {self.shape[0] * self.upsample_factor:.0f}, {self.shape[1] * self.upsample_factor:.0f}, {self.shape[2] * self.upsample_factor:.0f}"
        
        self.status.showMessage(message)

    # ---------------- 2D slices ----------------
    def _make_seg_overlay(self, seg2d):
        """Given a seg2d RGBA slice, apply opacity and return overlay."""
        overlay = seg2d.copy()
        overlay[..., 3] *= (self.opacity_slider.value() / 100.0) # Alpha
        overlay = np.transpose(overlay, (1, 0, 2))
        overlay = np.fliplr(overlay)
        return overlay

    def _get_axial(self) -> np.ndarray:
        slice2d = self.volume[:, :, self.position[2]]
        slice2d = np.fliplr(slice2d.T)  # transpose for correct orientation

        if self.upsample_enabled:
            slice2d = fast_mri_slice_upsample(slice2d, self.upsample_factor)

        return slice2d

    def _get_coronal(self) -> np.ndarray:
        slice2d = self.volume[:, self.position[1], :]
        slice2d = np.fliplr(slice2d.T)  # transpose for correct orientation
        
        if self.upsample_enabled:
            slice2d = fast_mri_slice_upsample(slice2d, self.upsample_factor)

        return slice2d

    def _get_sagittal(self) -> np.ndarray:
        slice2d = self.volume[self.position[0], :, :]
        slice2d = np.fliplr(slice2d.T)  # transpose for correct orientation
        
        if self.upsample_enabled:
            slice2d = fast_mri_slice_upsample(slice2d, self.upsample_factor)

        return slice2d

    def _get_axial_segmentation(self) -> np.ndarray:
        if self.segmentation_volume_rgb is not None and self.seg_checkbox.isChecked():
            seg_slice2d = self._make_seg_overlay(self.segmentation_volume_rgb[:, :, self.position[2]])
            if self.upsample_enabled:
                seg_slice2d = fast_seg_slice_upsample(seg_slice2d, self.upsample_factor)
        else:
            seg_slice2d = None
        return seg_slice2d

    def _get_coronal_segmentation(self) -> np.ndarray:
        if self.segmentation_volume_rgb is not None and self.seg_checkbox.isChecked():
            seg_slice2d = self._make_seg_overlay(self.segmentation_volume_rgb[:, self.position[1], :])
            if self.upsample_enabled:
                seg_slice2d = fast_seg_slice_upsample(seg_slice2d, self.upsample_factor)
        else:
            seg_slice2d = None
        return seg_slice2d
    
    def _get_sagittal_segmentation(self) -> np.ndarray:
        if self.segmentation_volume_rgb is not None and self.seg_checkbox.isChecked():
            seg_slice2d = self._make_seg_overlay(self.segmentation_volume_rgb[self.position[0], :, :])
            if self.upsample_enabled:
                seg_slice2d = fast_seg_slice_upsample(seg_slice2d, self.upsample_factor)
        else:
            seg_slice2d = None
        return seg_slice2d
    
    def _voxel_to_display(self, v):
        return (v + 0.5) * self._init_upsample_factor
    
    # ---------------- construction of segmentation rgb volume -------------------------
    def _construct_seg_rgb_volume(self,):
        h, w, d = self.volume.shape
        self.segmentation_volume_rgb = np.zeros((h, w, d, 4), dtype=np.float32)
        for idx, label in self.labels.items():
            mask = (label["mask"] == 1)
            self.segmentation_volume_rgb[mask, :] = label["color"]

    def _construct_seg_labels(self,) -> np.ndarray:
        h, w, d = self.volume.shape
        seg_labels = np.zeros((h, w, d), dtype=np.uint8)
        for idx, label in self.labels.items():
            seg_labels[label["mask"] == 1] = idx

        return seg_labels

    # ---------------- Update Canvases -----------------------
    def _update_2d_slices(self):
        self.axial_canvas.show_slice(self._get_axial())
        self.coronal_canvas.show_slice(self._get_coronal())
        self.sagittal_canvas.show_slice(self._get_sagittal())

    def _update_2d_segmentations(self):
        self.axial_canvas.show_segmentations(self._get_axial_segmentation())
        self.coronal_canvas.show_segmentations(self._get_coronal_segmentation())
        self.sagittal_canvas.show_segmentations(self._get_sagittal_segmentation())

    def _update_crosshairs(self):
        self.axial_canvas.set_crosshair(
            self._voxel_to_display(self.shape[0] - 1 - self.position[0]),
            self._voxel_to_display(self.position[1])
        )

        self.coronal_canvas.set_crosshair(
            self._voxel_to_display(self.shape[0] - 1 - self.position[0]),
            self._voxel_to_display(self.position[2])
        )

        self.sagittal_canvas.set_crosshair(
            self._voxel_to_display(self.shape[1] - 1 - self.position[1]),
            self._voxel_to_display(self.position[2])
        )

    def _update_canvas_sliders(self):
        self.axial_slider.blockSignals(True)
        self.coronal_slider.blockSignals(True)
        self.sagittal_slider.blockSignals(True)

        self.axial_slider.setValue(self.position[2])
        self.coronal_slider.setValue(self.position[1])
        self.sagittal_slider.setValue(self.position[0])

        self.axial_slider.blockSignals(False)
        self.coronal_slider.blockSignals(False)
        self.sagittal_slider.blockSignals(False)

        self.axial_label.setText(f"{self.position[2] + 1}/{self.shape[2]}")
        self.coronal_label.setText(f"{self.position[1] + 1}/{self.shape[1]}")
        self.sagittal_label.setText(f"{self.position[0] + 1}/{self.shape[0]}")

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

    # ---------------- Canvas click handling ----------------
    def canvas_clicked(self, canvas):
        for c in [self.axial_canvas, self.sagittal_canvas, self.coronal_canvas]:
            c.is_focused = (c is canvas)
            c.draw_focus_border()
        self.focused_canvas = canvas

    def _display_to_voxel(self, xpix: float, ypix: float) -> Tuple[int, int]:
        x = round((xpix) / self._init_upsample_factor)
        y = round((ypix) / self._init_upsample_factor)
        return x, y
    
    # ---------------- Drag callbacks ----------------
    def _on_axial_drag(self, xpix: float, ypix: float):
        x, y = self._display_to_voxel(xpix, ypix)
        self.position[0] = np.clip(self.shape[0] - 1 - x, 0, self.shape[0] - 1)
        self.position[1] = np.clip(y, 0, self.shape[1] - 1)
        self._update_all()

    def _on_coronal_drag(self, xpix: float, ypix: float):
        x, y = self._display_to_voxel(xpix, ypix)
        self.position[0] = np.clip(self.shape[0] - 1 - x, 0, self.shape[0] - 1)
        self.position[2] = np.clip(y, 0, self.shape[2] - 1)
        self._update_all()

    def _on_sagittal_drag(self, xpix: float, ypix: float):
        x, y = self._display_to_voxel(xpix, ypix)
        self.position[1] = np.clip(self.shape[1] - 1 - x, 0, self.shape[1] - 1)
        self.position[2] = np.clip(y, 0, self.shape[2] - 1)
        self._update_all()

    # ---------------- Scroll callbacks ----------------
    def _on_axial_scroll(self, step):
        # axial = Z axis slice
        self.position[2] = np.clip(self.position[2] + step, 0, self.shape[2]-1)
        self._update_all()

    def _on_coronal_scroll(self, step):
        # coronal = Y axis slice
        self.position[1] = np.clip(self.position[1] + step, 0, self.shape[1]-1)
        self._update_all()

    def _on_sagittal_scroll(self, step):
        # sagittal = X axis slice
        self.position[0] = np.clip(self.position[0] + step, 0, self.shape[0]-1)
        self._update_all()

    # ---------------- Slider callbacks ----------------
    def _slider_axial(self, value):
        self.position[2] = value
        self._update_all()

    def _slider_coronal(self, value):
        self.position[1] = value
        self._update_all()

    def _slider_sagittal(self, value):
        self.position[0] = value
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
        axial_row = QtWidgets.QHBoxLayout()
        axial_row.addWidget(self.axial_label)
        axial_row.addWidget(self.axial_slider)
        axial_row.addWidget(self.axial_max_btn)
        grid.addLayout(axial_row, 0, 0)

        coronal_row = QtWidgets.QHBoxLayout()
        coronal_row.addWidget(self.coronal_label)
        coronal_row.addWidget(self.coronal_slider)
        coronal_row.addWidget(self.coronal_max_btn)
        grid.addLayout(coronal_row, 0, 1)

        sagittal_row = QtWidgets.QHBoxLayout()
        sagittal_row.addWidget(self.sagittal_label)
        sagittal_row.addWidget(self.sagittal_slider)
        sagittal_row.addWidget(self.sagittal_max_btn)
        grid.addLayout(sagittal_row, 2, 0)

        axial_row_2 = QtWidgets.QHBoxLayout()
        grid.addLayout(axial_row_2, 2, 1)

        # 3) Re-add canvases
        grid.addWidget(self.axial_canvas,    1, 0)
        grid.addWidget(self.coronal_canvas,  1, 1)
        grid.addWidget(self.sagittal_canvas, 3, 0)
        grid.addWidget(self.axial_canvas_2,  3, 1)

        # 4) Restore good stretch factors
        grid.setRowStretch(1, 1)
        grid.setRowStretch(3, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        # 5) Update geometry
        # self.centralWidget().updateGeometry()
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
        r, g, b, a = self.labels[label_idx]["color"]
        active_label_color = (r, g, b, 0.25)

        for canvas in (self.axial_canvas, self.coronal_canvas, self.sagittal_canvas):
            canvas.set_brush_color(active_label_color)

    def _on_label_updated(self, label_idx, name, color):
        self.labels[label_idx]["name"] = name
        self.labels[label_idx]["color"] = color
        self.label_panel.set_labels(self.labels)

        self._construct_seg_rgb_volume()
        self._update_2d_segmentations()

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
        pass

    def _resize_label_3d(self, sign):
        """
        sign = '+' expand based on probability threshold (preferred)
        sign = '-' shrink based on probability threshold (preferred)
        OR fallback morphological dilation/erosion.
        """
        pass

    def _rotate_label_3d(self, angle_deg=5):
        pass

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
        
        cx, cy = self._display_to_voxel(event.xdata, event.ydata)
        cx += 1 # because of a half-pixel coordinate mismatch between matplotlib and the data

        self._paint_circle(canvas, cx, cy)
        self._construct_seg_rgb_volume()
        self._update_2d_segmentations()
        self._update_status()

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
                    k = self.position[2]

                elif canvas is self.coronal_canvas:
                    i = self.shape[0] - x2
                    j = self.position[1]
                    k = y2

                elif canvas is self.sagittal_canvas:
                    i = self.position[0]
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
        value = 1 if self.brush_mode == "paint" else 0
        self.labels[self.active_label]["mask"][i, j, k] = value

    # ---------- Selecting Main Volume showed -----------------
    def _change_modality(self):
        #TODO
        self._update_all()

    def _toggle_filter_checkbox(self, state):
        enabled = (state == QtCore.Qt.Checked)
        if enabled:
            print("enabled")
            self.volume = self._apply_volume_normalization(self.backup_volume, pmin=0.5, pmax=99.5)
        else:
            self.volume = self.backup_volume.copy()

        self._update_all()

    def _apply_volume_normalization(self, volume: np.ndarray, brainmask: np.ndarray = None, pmin=1, pmax=99) -> np.ndarray:
        volume = volume.copy()
        
        if brainmask is None:
            brainmask = volume > 0
            
        lo, hi = enhance.compute_volume_normalization(volume, brainmask, pmin, pmax)
        volume = enhance.apply_volume_normalization(volume, lo, hi)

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

        # self._update_canvases_figures()
        self._update_all()

    def _upsample_slider_change(self, value):
        self.upsample_factor = float(value)
        self._update_all()

    # ---------------- Load volumes ----------------
    def _load_Nifti_volume(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load Nifti File", "", "NIfTI (*.nii *.nii.gz)"
        )
        if not path:
            return

        self.load_path = Path(path).parent
        patient_id = os.path.basename(path)
        try:
            self.patient_id = int(patient_id)
        except:
            patient_id = 0
        
        data, aff = load_volume(path, np.float32)
        self._load_new_volume(data, aff, modality="")
        
        self._update_all()
        
    def _load_new_volume(self, data: np.ndarray, aff: np.ndarray, modality: str = "T1"):
        self.current_modality = modality
        data = data.copy()
        aff = aff.copy()
        self.backup_volume = data.copy()
        if self.filter_checkbox.isChecked():
            self.volume = self._apply_volume_normalization(data, pmin=1, pmax=99)
        else:
            self.volume = data
        self.affine = aff

        self.shape = self.volume.shape[:3]
        self.position = [s // 2 for s in self.shape]  # initial crosshair at center
        
        sx = np.linalg.norm(self.affine[:3,0])   # spacing along i axis (rows of data)
        sy = np.linalg.norm(self.affine[:3,1])   # spacing along j axis (cols of data)
        sz = np.linalg.norm(self.affine[:3,2])   # spacing along k axis (slice thickness)
        self.axial_canvas.aspect = sy / sx
        self.coronal_canvas.aspect = sz / sx
        self.sagittal_canvas.aspect = sz / sy
        self.axial_canvas_2.aspect = sy / sx

        # update slider ranges
        self.axial_slider.setRange(0, self.shape[2] - 1)
        self.coronal_slider.setRange(0, self.shape[1] - 1)
        self.sagittal_slider.setRange(0, self.shape[0] - 1)
        self.axial_slider.setValue(self.position[2])
        self.coronal_slider.setValue(self.position[1])
        self.sagittal_slider.setValue(self.position[0])
        self.axial_label.setText(f"{self.position[2] + 1}/{self.shape[2]}")
        self.coronal_label.setText(f"{self.position[1] + 1}/{self.shape[1]}")
        self.sagittal_label.setText(f"{self.position[0] + 1}/{self.shape[0]}")

        self.upsample_factor = float(self._init_upsample_factor)
        self.upsample_slider.setValue(self._init_upsample_factor)

    def _load_segmentation(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load Segmentations File", "", "NIfTI (*.nii *.nii.gz)"
        )
        if not path:
            return
        
        self.load_path = Path(path).parent

        seg, aff = load_volume(path, np.float32)
        seg = seg.astype(np.int8)

        rng = np.random.default_rng(0)
        for mask_channel in np.unique(seg):
            if mask_channel == 0:
                continue
            color = np.array(tuple(rng.random(3)) + (1.0,), dtype=np.float32) # RGBA
            self.labels[mask_channel] = {
                "name": "",
                "mask": np.where(seg == mask_channel, 1, 0),
                "color": color,
            }

        self.label_panel.set_labels(self.labels)

        self._construct_seg_rgb_volume()
        self._update_all()

    def _save_segmentation_nifti(self):
        path, x = QtWidgets.QFileDialog.getSaveFileName(self, "Save Segmentations", str(self.load_path / "Segmentations"), "NIfTI (*.nii.gz *.nii)")
        if not path:
            return

        nib.save(
            nib.Nifti1Image(
                self._construct_seg_labels(),
                affine=self.affine
            ), 
            path
        )

    def _toggle_seg_visibility(self, state):
        self._construct_seg_rgb_volume()
        self._update_all()

    def _change_seg_opacity(self, value):
        self._update_all()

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
        self.position = None
        self.backup_volume = None

        self.current_modality = ""
        self.focused_canvas = None

        self.segmentation_volume_rgb = None

        self.active_label = None
        self.labels = dict()
        self.label_panel.set_labels(self.labels)

        self.patient_id = 0

        self.axial_canvas.show_empty()
        self.coronal_canvas.show_empty()
        self.sagittal_canvas.show_empty()
        self.upsample_factor = float(self._init_upsample_factor)

    def _test_init(self):
        data, aff = load_volume("./test_nifti_files/abscess/54/subject_054_FLAIR.nii.gz", np.float32)
        self.current_modality = "FLAIR"
        self._load_new_volume(data, aff, modality="FLAIR")

        seg, aff = load_volume("./test_nifti_files/abscess/54/subject_054_brain_mask.nii.gz", np.float32)
        seg = seg.astype(np.int8)
        
        rng = np.random.default_rng(0)
        for mask_channel in np.unique(seg):
            if mask_channel == 0:
                continue
            color = np.array(tuple(rng.random(3)) + (1.0,), dtype=np.float32) # RGBA
            self.labels[mask_channel] = {
                "name": "",
                "mask": np.where(seg == mask_channel, 1, 0),
                "color": color,
            }

        self.label_panel.set_labels(self.labels)

        self._construct_seg_rgb_volume()
        self._update_all()


def main():
    app = QtWidgets.QApplication(sys.argv)
    viewer = ViewerApp()
    viewer.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
