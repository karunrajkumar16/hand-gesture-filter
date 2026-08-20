STYLES = [
    {"name": "Thermal / Heatmap"},
    {"name": "Classic Oil Painting"},
    {"name": "Pop Art"},
    {"name": "Watercolor Sketch"},
    {"name": "Cyberpunk Neon"},
    {"name": "Pencil Sketch"},
    {"name": "Pixel Art"},
    {"name": "Comic Book"},
    {"name": "Charcoal"},
    {"name": "Vaporwave"},
    {"name": "Studio Ghibli Sky"},
    {"name": "VHS Tape"},
    {"name": "RGB Glitch"},
    {"name": "Matrix Code"},
    {"name": "Infrared"},
    {"name": "Halftone"},
    {"name": "Flame"},
    {"name": "X-Ray"},
    {"name": "Duotone"},
    {"name": "Radiation"},
    {"name": "Cyber Scan"},
    {"name": "Flame Rider"},
]


def get_style(index):
    return STYLES[index % len(STYLES)]


def style_count():
    return len(STYLES)
