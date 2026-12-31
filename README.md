# Lithophane Moon Generator

Lithophane Moon Generator is a free, local Python application that turns a photograph into a hollow lunar lithophane for 3D printing. Bright areas become thinner walls and transmit more light. Dark areas become thicker walls. The application includes portrait preparation, lunar map composition, selenographic positioning, interactive 3D inspection, and binary STL export.

## Features

- Portrait treatment with face detection, foreground masking, rotation, zoom, and CUDA acceleration when available.
- Import of an already prepared portrait.
- Photo placement anywhere on the Moon using latitude and longitude, or presets for Copernicus, Plato, Tycho, and Tsiolkovskiy.
- Tone normalization between the portrait and lunar maps.
- Internal or external relief.
- Flat base cut with a circular opening for better first-layer adhesion.
- Interactive 3D preview before exporting.
- Binary STL output in millimeters.

## Requirements

- Windows with Python 3.10–3.12 and Tkinter.
- NumPy, OpenCV (`opencv-python-headless`), Pillow, and ONNX Runtime.
- CUDA is optional.

The application checks dependencies at startup and asks before installing missing packages. For an isolated environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe lua_em_litofania.py
```

## Quick start

1. Run `py -3.12 lua_em_litofania.py`.
2. In **Files**, choose a photograph. Put images in `photos/` for convenient discovery, or use **Browse**.
3. Click **Treat photo**. Adjust rotation or zoom and treat it again if needed. Use **Import treated photo** when the portrait is already prepared.
4. In **Moon composition**, choose the location, angular width, and opacity, then click **Preview**. Use **Update preview** after changing a setting.
5. In **Generate STL**, choose internal or external relief and inspect **3D model**. Drag to rotate and use the mouse wheel to zoom.
6. Click **Export STL…** and open the result in your slicer using millimeters.

The default example uses a 20 cm diameter, 0.8–3.2 mm wall thickness, a 33.5 mm base opening, 120° angular width, and 100% photo opacity.

## Saving files

For a source photo named `test.jpg`, the suggested names are:

| Action | Suggested file | Purpose |
| --- | --- | --- |
| Save treated portrait | `test_edited.png` | Reuse the prepared portrait in another session. |
| Save Moon map | `test_moon.png` | Save the 4096 × 2048 16-bit equirectangular composition. |
| Export STL | `test.stl` | Open the printable mesh in a slicer. |

The native operating-system **Save As** dialog starts in `exports/`. You can choose another folder and filename.

## Inputs and lunar coordinates

The image picker accepts PNG, JPG/JPEG, BMP, WebP, GIF, and TIFF. Animated images use their first frame. Custom lunar maps must be equirectangular with a 2:1 width-to-height ratio and 8-bit or 16-bit unsigned samples.

In **Moon composition → Lunar location**, select a preset or choose **Custom**. Latitude ranges from −90° south to +90° north. Longitude ranges from −180° to +180°, with east positive. The Moon is rotated before the base is cut, so the portrait center faces forward and the opening remains directly below it. The base ring is flat at Z = 0.

## Project folders

| Folder | Contents |
| --- | --- |
| `assets/` | Downloaded lunar height and albedo maps. |
| `photos/` | Input photographs and prepared portraits. |
| `exports/` | Initial folder for saved portraits, maps, and STL files. |
| System temporary directory | Per-session files. They are removed when the application closes normally. |
| `~/.cache/portrait/` | Cached ONNX models. |

The lunar maps are downloaded from the [NASA CGI Moon Kit](https://science.nasa.gov/svs/cgi-moon-kit/). The links are embedded in the Python script, so `references.txt` is not required.

## Command line portrait treatment

With a photo argument, the script runs only the portrait treatment:

```powershell
py -3.12 lua_em_litofania.py photos/test.jpg -o test_edited.png --preview preview.png
py -3.12 lua_em_litofania.py --help
```

## Validation

The MVP was tested on Windows with Python 3.12. Tests covered portrait treatment, PNG and JPEG import, location changes, opacity zero, native save dialogs, map saving, internal and external STL export, invalid dimensions, and temporary-directory cleanup. The STL test meshes were closed, used opposite edge directions, preserved the 33.5 mm opening, and kept the base ring at Z = 0. The interactive preview uses up to 144 segments for responsiveness. The exported STL uses the segment count selected in the form.

Physical print testing is still needed to measure first-layer adhesion and final optical contrast under the intended filament and lighting.

## License

This project is intended to remain free for everyone. Add the repository license that best matches how you want others to reuse and distribute the code.
