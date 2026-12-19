"""Utilidades para crear enlaces y códigos QR de participación de feria."""

import ipaddress
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import qrcode


def build_participation_url(base_url):
    """Construye la URL pública del portal y rechaza direcciones incompletas."""
    parsed = urlsplit(str(base_url).strip())
    hostname = parsed.hostname
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or hostname is None
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError(
            "Ingresa la URL pública completa, por ejemplo "
            "https://mi-stand.example.com."
        )
    try:
        parsed.port
    except ValueError:
        raise ValueError("La URL contiene un puerto inválido.") from None
    normalized_hostname = hostname.rstrip(".").lower()
    try:
        address = ipaddress.ip_address(normalized_hostname)
    except ValueError:
        address = None
    if (
        normalized_hostname == "localhost"
        or normalized_hostname.endswith(".localhost")
        or (address is not None and address.is_loopback)
    ):
        raise ValueError(
            "La dirección debe ser accesible desde el celular; no uses localhost "
            "ni una IP de loopback."
        )

    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query["participar"] = "1"
    return urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path or "/",
            urlencode(query),
            parsed.fragment,
        )
    )


def make_qr_image(url):
    """Devuelve una imagen PIL de alta corrección para imprimir en el stand."""
    code = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=10,
        border=4,
    )
    code.add_data(url)
    code.make(fit=True)
    return code.make_image(fill_color="#123d32", back_color="white").convert("RGB")
