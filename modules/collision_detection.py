def detect_cushion_contact(previous_distance, current_distance, threshold=8.0):
    """
    Aturan awal untuk kandidat kontak cushion berdasarkan jarak pusat bola
    ke garis cushion. Perlu disesuaikan dengan hasil kalibrasi dan radius bola.
    """
    return previous_distance > threshold and current_distance <= threshold
