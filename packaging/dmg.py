# dmgbuild's settings for the Mac app's disk image (make dmg): the app beside a link to Applications to drag it
# onto. dmgbuild writes the window's layout itself, so it needs no Finder and works on a CI runner.
import os.path

app = defines["app"]
files = [app]
symlinks = {"Applications": "/Applications"}
icon = os.path.join(app, "Contents/Resources/AppIcon.icns")
format = "UDZO"
filesystem = "HFS+"
# The size dmg-background.svg is drawn at; its arrow runs between the two icons below.
window_rect = ((200, 200), (600, 400))
background = defines["background"]
icon_size = 128
text_size = 13
icon_locations = {os.path.basename(app): (150, 180), "Applications": (450, 180)}
