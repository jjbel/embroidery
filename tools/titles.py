"""The two title pictures Mom made: the hoop, and the flowered cover page."""
import os, cv2
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/source/Stitches/Gemini_Generated_Image_"


def picture(name):
    if name == "cover": return cv2.imread(D + "e6f899eb0efa3a69.png"), None
    im = cv2.imread(D + "255c85eba3cdbe42.png"); h, w = im.shape[:2]          # the satin-stitched hoop, turned level
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -9.5, 1.0)
    im = cv2.warpAffine(im, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return im[52:710, 150:1194].copy(), (name.split("-") + ["satin"])[1]
