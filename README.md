# AquaMind AI
Farmer Mode (Telugu/Hindi/English, mobile-first, voice) + Expert Mode (analytics, map, ML metrics, agents, what-if, reports).
Both call the same Flask backend and the same scikit-learn GradientBoosting model.

## Run
    pip install -r requirements.txt
    python app.py        # open http://localhost:5000  (on phone: http://<PC-IP>:5000 on same Wi-Fi)

## Important
- All groundwater/rain history is SYNTHETIC DEMO DATA (labelled in UI). Replace `load_history()` in app.py with CGWB / India-WRIS data.
- Weather is NOT live: monthly climatology of the demo data is used and the UI says so.
- Agents run rule-based with no API key. Set ANTHROPIC_API_KEY to add an LLM summary on top.
- Crop water needs in CROPS are rough planning values - verify with local agriculture officers.
- Voice depends on the phone: Chrome/Android gives best Telugu/Hindi support; the UI tells users when a voice is missing.
- Map tiles and Leaflet load from the internet; a location list is the offline fallback.
