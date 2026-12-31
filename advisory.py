def advise(disease, moisture):
    if disease.endswith("healthy"):
        if moisture < 35:
            return {"advice": "Irrigate", "reason": "Crop is healthy but the soil is dry."}
        return {"advice": "Wait", "reason": "Crop is healthy and soil moisture is fine."}
    if moisture > 70:
        return {"advice": "Spray", "reason": "Disease found and wet soil can spread it, so spray today."}
    return {"advice": "Spray", "reason": "Disease detected, so start treatment early."}