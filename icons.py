"""Ikon SVG buatan sendiri untuk Trashify. Tidak memakai emoji atau pustaka ikon."""
import base64

# Tempat sampah dengan tiga garis: organik (hijau), anorganik (kuning), B3 (merah).
LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="14" fill="#18211c"/>'
    '<path d="M25 15v-2a4 4 0 0 1 4-4h6a4 4 0 0 1 4 4v2" fill="none" stroke="#f4f7f5" stroke-width="4"/>'
    '<rect x="11" y="15" width="42" height="6" rx="3" fill="#f4f7f5"/>'
    '<path d="M15 25h34l-2.6 26.5a5 5 0 0 1-5 4.5H22.6a5 5 0 0 1-5-4.5z" fill="#f4f7f5"/>'
    '<g stroke-width="5" stroke-linecap="round">'
    '<path d="M24.5 32.5l1 16" stroke="#16a34a"/>'
    '<path d="M32 32.5v16" stroke="#eab308"/>'
    '<path d="M39.5 32.5l-1 16" stroke="#dc2626"/>'
    '</g></svg>'
)

# Isi ikon garis pada kanvas 24x24.
_PATHS = {
    'organik': '<path d="M5 19C3 10 9 4 20 4c0 11-6 17-15 15z"/><path d="M4 21c2-5 5-8 10-11"/>',
    'anorganik': '<path d="M10 2h4v4l2 3.5V20a2 2 0 0 1-2 2h-4a2 2 0 0 1-2-2V9.5L10 6z"/><path d="M8 12h8M8 17h8"/>',
    'B3': '<path d="M12 3 22 20.5H2z"/><path d="M12 9.5v5M12 17.4v.2"/>',
    'upload': '<path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
    'camera': '<path d="M3 8h4l2-3h6l2 3h4v12H3z"/><circle cx="12" cy="13.5" r="3.5"/>',
    'chip': '<rect x="6" y="6" width="12" height="12" rx="1.5"/><rect x="10" y="10" width="4" height="4"/>'
            '<path d="M9 6V2M15 6V2M9 22v-4M15 22v-4M6 9H2M6 15H2M22 9h-4M22 15h-4"/>',
    'steps': '<circle cx="5" cy="5" r="2"/><circle cx="5" cy="19" r="2"/><path d="M5 7v10M11 5h10M11 12h10M11 19h10"/>',
    'team': '<circle cx="9" cy="8" r="3.5"/><path d="M2 20c0-4 3-6.5 7-6.5s7 2.5 7 6.5"/>'
            '<path d="M16 4.8a3.5 3.5 0 0 1 0 6.4M18.5 14.2c2.2 1 3.5 3 3.5 5.8"/>',
    'image': '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8.5" cy="9.5" r="1.5"/><path d="m4 18 5.5-5 3.5 3 3-2.5 4.5 4"/>',
    'chart': '<path d="M3 21h18M6 17v-5M12 17V5M18 17V9"/>',
    'result': '<path d="M9 4H5v17h14V4h-4"/><rect x="9" y="2.5" width="6" height="3.5" rx="1"/><path d="m8.5 13.5 2.5 2.5 4.5-5"/>',
    'bin': '<path d="M4 6.5h16M9 6.5V3h6v3.5M6 6.5 7 21h10l1-14.5M10 11v6M14 11v6"/>',
}


def _img(svg, size):
    data = base64.b64encode(svg.encode()).decode()
    return (f'<img src="data:image/svg+xml;base64,{data}" width="{size}" height="{size}" '
            f'alt="" style="vertical-align:middle;flex:none">')


def logo(size=56):
    return _img(LOGO_SVG, size)


def icon(name, color='#e8ede9', size=24):
    return _img(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{_PATHS[name]}</svg>',
        size,
    )
