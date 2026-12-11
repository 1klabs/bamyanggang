# dmgbuild's settings for Bamyanggang.app's disk image (make dmg): the app beside a link to Applications.
#   dmgbuild -s tools/dmg.py -D app=.build/Bamyanggang.app -D background=.build/dmg-background.tiff Bamyanggang .build/bamyanggang.dmg
import os.path

app = defines["app"]
files = [app]
symlinks = {"Applications": "/Applications"}
# The volume wears the app's icon, when actool wrote an .icns for the .icon.
icns = os.path.join(app, "Contents/Resources/AppIcon.icns")
if os.path.exists(icns):
    icon = icns
format = "ULFO"
# The size .github/files/dmg-background.svg is drawn at; its arrow runs between the two icons below.
window_rect = ((200, 200), (540, 320))
background = defines["background"]
icon_size = 128
icon_locations = {os.path.basename(app): (140, 140), "Applications": (400, 140)}
