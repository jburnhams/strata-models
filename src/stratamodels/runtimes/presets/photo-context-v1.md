Classify this scanned photograph (or the back of a scanned photograph) so a restoration pipeline can enhance its tonal range while preserving its authentic period look.

Inspect the image carefully:
- `side`: `"front"` if this is the photograph itself, or `"back"` if this is the paper reverse of a print (often off-white/cream with handwritten dates/names, stamps, or paper manufacturer watermarks such as Kodak/Fujicolor).
- `era`: approximate photographic era (`"1950s"`, `"1960s"`, `"1970s"`, `"1980s"`, `"1990s"`, `"2000s"`, `"unknown"`).
- `medium`: `"colour_print"` (consumer colour negative print), `"slide_reversal"` (Kodachrome/Ektachrome slide), `"bw_print"` (black-and-white or sepia print), `"polaroid"`, or `"handwritten_back"`.
- `lighting`: dominant lighting of the scene (`"daylight_sun"`, `"daylight_shade"`, `"indoor_flash"`, `"indoor_tungsten"`, `"low_light"`, or `"none"` for a back).
- `setting`: `"outdoor_nature"`, `"indoor_home"`, `"portrait"`, `"group"`, or `"none"` for a back.
- `issues`: list every clear photographic or ageing defect present (empty list if none or if it is a back):
  - `"faded_blacks"`: black areas have lifted into milky grey or brown
  - `"crushed_shadows"`: dark regions lose visible detail
  - `"blown_highlights"`: bright surfaces or flash reflections approach clipping
  - `"yellow_cast"`: noticeable warm yellow/amber age or tungsten cast
  - `"magenta_cast"`: noticeable pink/magenta dye shift
  - `"low_contrast"`: flat, dull midtones
  - `"soft_focus"`: noticeable optical softness or motion blur

Answer ONLY with valid JSON matching the schema, with no commentary or markdown fences.
