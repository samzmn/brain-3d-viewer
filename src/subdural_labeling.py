import sys
import os
from typing import Tuple, Dict

import numpy as np
import nibabel as nib
from PyQt5 import QtWidgets, QtCore, QtGui
from matplotlib.backend_bases import MouseEvent

from utils import load_volume, resource_path, fast_mri_slice_upsample, fast_seg_slice_upsample
import enhance
import segmenting
from widgets import LabelPanel, SliceCanvas
from base_viewer import ViewerApp

class CTViewer(ViewerApp):
    def __init__(self):
        super().__init__()

        self.line_enabled = False
        # State
        self.line_start = None          # (x, y) in image coordinates
        self.line_end = None            # temporary endpoint while moving
        self.line_preview = None        # current mouse position
        self.line_finished = False

        self._test_init()

    def _init_toolbar(self):
        super()._init_toolbar()
        # 4th toolbar (Line Tools)  ---------------------------------------------------------------------------------------
        toolbar4 = QtWidgets.QToolBar("Line Tools", self)
        self.addToolBarBreak()
        self.addToolBar(QtCore.Qt.TopToolBarArea, toolbar4)

        self.line_checkbox = QtWidgets.QCheckBox("Line")
        self.line_checkbox.toggled.connect(self._toggle_brush)
        toolbar4.addWidget(self.line_checkbox)

        toolbar4.addSeparator()

    def _window_image(self, img, level, width):
        # Typical CT Hounsfield Units:
        # Air      -1000
        # Lung      -800
        # Fat       -100
        # Water       0
        # Muscle     40
        # Bone     1000+
        low = level - width / 2
        high = level + width / 2
        return np.clip(img, low, high)

    def _apply_volume_normalization(self, volume: np.ndarray, brainmask: np.ndarray = None, pmin=1, pmax=99) -> np.ndarray:
        volume = volume.copy()
        
        volume = self._window_image(volume, 20, 80) # 40,80 for brain  -600, 1500 for lung  300, 1500 for bone

        if brainmask is None:
            brainmask = volume > 0
            
        lo, hi = enhance.compute_volume_normalization(volume, brainmask, pmin, pmax)
        volume = enhance.apply_volume_normalization(volume, lo, hi)

        return volume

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

            # ALT → line mode (momentary)
            if modifiers & QtCore.Qt.AltModifier:
                self._toggle_Line_mode(True)
            else:
                self._toggle_Line_mode(False)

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

            # ALT released → disable line
            if not (modifiers & QtCore.Qt.AltModifier):
                self._toggle_line_mode(False)

        return super().eventFilter(obj, event)
    
    def focusOutEvent(self, event):
        self._toggle_brush_mode(False)
        self._toggle_zoom_mode(False)
        self._toggle_line_mode(False)
        super().focusOutEvent(event)

    def _toggle_line_mode(self, enabled: bool):
        self.line_enabled = enabled
        self.line_checkbox.setChecked(enabled)

    def _test_init(self):
        data, aff = load_volume("./test_nifti_files/subdural/3801246/brain.nii.gz", np.float32)
        self._load_new_volume(data, aff, modality="ct")

        self._update_all()

def main():
    app = QtWidgets.QApplication(sys.argv)
    viewer = CTViewer()
    viewer.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
