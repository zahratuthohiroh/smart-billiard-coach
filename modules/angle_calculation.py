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
