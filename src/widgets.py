import sys
from typing import Tuple, Dict

import numpy as np
from PyQt5 import QtWidgets, QtCore, QtGui
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.backend_bases import MouseEvent
import matplotlib.patches as patches

from utils import load_volume, resource_path, fast_mri_slice_upsample
import enhance

import pyvista as pv
from skimage.measure import marching_cubes
from pyvistaqt import QtInteractor

# ------------------------------------------------------------
# LabelPanel: shows label colors + selection
# ------------------------------------------------------------
class LabelPanel(QtWidgets.QWidget):
    label_selected = QtCore.pyqtSignal(int)
    label_updated = QtCore.pyqtSignal(int, str, tuple)  # index, name, color

    def __init__(self, parent=None):
        super().__init__(parent)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setAlignment(QtCore.Qt.AlignTop)

        self.label_list = QtWidgets.QListWidget()
        self.label_list.itemClicked.connect(self.on_item_clicked)

        self.current_label_display = QtWidgets.QLabel("Selected Label: None")

        self.edit_name_btn = QtWidgets.QPushButton("Rename")
        self.edit_color_btn = QtWidgets.QPushButton("Change Color")

        self.edit_name_btn.clicked.connect(self.rename_label)
        self.edit_color_btn.clicked.connect(self.change_color)

        layout.addWidget(QtWidgets.QLabel("Labels:"))
        layout.addWidget(self.label_list)
        layout.addWidget(self.current_label_display)
        layout.addWidget(self.edit_name_btn)
        layout.addWidget(self.edit_color_btn)

        self.setMaximumWidth(220)

        self.segmentations = {}
        self.current_label = None

    def set_labels(self, segmentations: Dict):
        self.label_list.clear()

        for index, seg in segmentations.items():
            self.segmentations[index] = {
                "name": seg["name"],
                "color": seg["color"],
            }

            item = QtWidgets.QListWidgetItem(f"{index}. {seg['name']}")

            pix = QtGui.QPixmap(20, 20)
            pix.fill(QtGui.QColor(*(int(c * 255) for c in seg["color"])))
            item.setIcon(QtGui.QIcon(pix))

            item.setData(QtCore.Qt.UserRole, index)
            self.label_list.addItem(item)

    def on_item_clicked(self, item):
        self.current_label = item.data(QtCore.Qt.UserRole)
        self.current_label_display.setText(
            f"Selected Label: {self.current_label}"
        )
        self.label_selected.emit(self.current_label)

    def rename_label(self):
        if self.current_label is None:
            return

        seg = self.segmentations[self.current_label]

        new_name, ok = QtWidgets.QInputDialog.getText(
            self,
            "Rename Label",
            "New name:",
            text=seg["name"]
        )

        if ok and new_name:
            seg["name"] = new_name
            self.label_updated.emit(
                self.current_label,
                seg["name"],
                tuple(seg["color"])
            )

    def change_color(self):
        if self.current_label is None:
            return

        seg = self.segmentations[self.current_label]

        initial = QtGui.QColor(*(int(c * 255) for c in seg["color"]))
        color = QtWidgets.QColorDialog.getColor(initial, self)

        if color.isValid():
            seg["color"] = (
                color.red() / 255,
                color.green() / 255,
                color.blue() / 255,
                1.,
            )

            self.label_updated.emit(
                self.current_label,
                seg["name"],
                tuple(seg["color"])
            )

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
            self.im = self.ax.imshow(slice2d, cmap='gray', aspect=self.aspect, origin='lower', interpolation='bilinear')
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
                alpha=0.4,
                linestyle='--',
                linewidth=0.6
            )

            self.hline = self.ax.axhline(
                y,
                color=(1.0, 0.4, 0.4),
                alpha=0.4,
                linestyle='--',
                linewidth=0.6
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
            self.on_drag(event.xdata, event.ydata) # for moving the position and cross hair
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


class Segmentation3DWidget(QtWidgets.QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.plotter = QtInteractor(self)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plotter)

        self.plotter.set_background("#000000")
        self.plotter.add_axes()
        self.plotter.show_axes()

    def set_segmentation(
        self,
        segmentation,
        affine,
        labels,
        opacity=1.0,
    ):
        """
        segmentation:
            NumPy array with shape (X, Y, Z)

        affine:
            4x4 NIfTI voxel-to-world affine

        """

        segmentation = np.asarray(segmentation)
        affine = np.asarray(affine)

        # if segmentation.ndim != 3:
        #     raise ValueError(
        #         "Segmentation must have shape (X, Y, Z)"
        #     )

        # if affine.shape != (4, 4):
        #     raise ValueError("Affine must be 4x4")

        self.plotter.clear()

        for c in range(1, 9):
            # Convert to binary mask
            mask = segmentation == c

            if not np.any(mask):
                continue

            # Pad to ensure closed surfaces at image boundaries
            padded_mask = np.pad(
                mask.astype(np.uint8),
                pad_width=1,
                mode="constant",
                constant_values=0
            )

            # Extract surface using marching cubes
            vertices, faces, normals, values = marching_cubes(
                padded_mask.astype(np.float32),
                level=0.5
            )

            # Correct coordinates because of padding
            vertices -= 1.0

            # Convert voxel coordinates to world coordinates
            world_vertices = (
                vertices @ affine[:3, :3].T
                + affine[:3, 3]
            )

            # PyVista face format:
            # [3, vertex_0, vertex_1, vertex_2, ...]
            faces_pv = np.column_stack([
                np.full(len(faces), 3),
                faces
            ]).astype(np.int64)

            faces_pv = faces_pv.ravel()

            # Construct mesh
            mesh = pv.PolyData(
                world_vertices,
                faces_pv
            )

            # Reverse winding if affine includes a reflection
            if np.linalg.det(affine[:3, :3]) < 0:
                mesh.flip_faces()

            # Smooth mesh geometry
            mesh = mesh.smooth(
                n_iter=20,
                relaxation_factor=0.01
            )

            # Display mesh
            name = labels[c]["name"]
                
            color = labels[c]["color"]

            self.plotter.add_mesh(
                mesh,
                name=name,
                color=color,
                opacity=opacity,
                smooth_shading=True,
                show_edges=False
            )

        self.plotter.reset_camera()
        self.plotter.render()

    def closeEvent(self, event):
        self.plotter.close()
        super().closeEvent(event)
