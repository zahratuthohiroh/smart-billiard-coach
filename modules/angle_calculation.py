import numpy as np

def calculate_incident_and_reflection(incoming_vector, outgoing_vector, normal_vector):
    """
    Hitung sudut terhadap normal cushion.
    Sudut dihitung antara vektor gerak dan normal permukaan.
    """
    def unit(vector):
        vector = np.asarray(vector, dtype=float)
        norm = np.linalg.norm(vector)
        if norm == 0:
            raise ValueError("Vektor tidak boleh nol.")
        return vector / norm

    incoming = unit(incoming_vector)
    outgoing = unit(outgoing_vector)
    normal = unit(normal_vector)

    incident = np.degrees(np.arccos(np.clip(abs(np.dot(incoming, normal)), -1, 1)))
    reflection = np.degrees(np.arccos(np.clip(abs(np.dot(outgoing, normal)), -1, 1)))
    return {
        "incident_angle_deg": float(incident),
        "reflection_angle_deg": float(reflection),
        "absolute_difference_deg": float(abs(incident - reflection)),
    }


def calculate_cushion_angles(incoming_vector, outgoing_vector, cushion_side):
    normal = {
        "left": (-1.0, 0.0),
        "right": (1.0, 0.0),
        "top": (0.0, -1.0),
        "bottom": (0.0, 1.0),
    }.get(str(cushion_side).lower())
    if normal is None:
        raise ValueError("cushion_side harus left, right, top, atau bottom.")
    return calculate_incident_and_reflection(incoming_vector, outgoing_vector, normal)
