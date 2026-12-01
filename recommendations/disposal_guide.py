DISPOSAL_GUIDE={
"cardboard":{"bin":"Paper and cardboard recycling","steps":["Keep dry and clean.","Flatten boxes.","Remove non-paper attachments where practical."],"caution":"Greasy or heavily soiled cardboard may not be accepted."},
"glass":{"bin":"Glass collection stream","steps":["Empty the container.","Rinse if required locally.","Keep broken glass safely contained."],"caution":"Mirrors, ceramics, bulbs and heat-resistant glass may need separate handling."},
"metal":{"bin":"Metal recycling","steps":["Empty the container.","Rinse residue if practical.","Contain sharp edges safely."],"caution":"Batteries and pressurised containers need separate handling."},
"paper":{"bin":"Paper recycling","steps":["Keep paper dry.","Remove plastic wrapping.","Bundle loose sheets if convenient."],"caution":"Tissues, laminated and heavily soiled paper may not be recyclable."},
"plastic":{"bin":"Plastic recycling, if accepted locally","steps":["Empty the container.","Rinse if required.","Check local rules for caps, labels and resin types."],"caution":"Not all plastic types are accepted by every programme."},
"trash":{"bin":"Residual waste / local special-disposal guidance","steps":["Check for a dedicated collection route.","Keep batteries, hazardous waste and e-waste out of general waste."],"caution":"The trash class is visual, not a hazard assessment."}}
FACTORS={"cardboard":.9,"glass":.3,"metal":4.0,"paper":.9,"plastic":1.5,"trash":0.0}
def estimate_impact(category,assumed_mass_kg=.05):
    return {"assumed_mass_g":int(assumed_mass_kg*1000),"estimated_kg_co2e_avoided":round(FACTORS.get(category,0)*assumed_mass_kg,4),
    "note":"Illustrative estimate using an assumed 50 g item and generic factors, not a measured saving or lifecycle assessment."}
