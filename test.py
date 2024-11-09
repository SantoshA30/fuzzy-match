from flask import Flask, request, jsonify
import scourgify
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Placeholder values, assuming a trained model and tokenizer (load these from saved files in production)
tokenizer = Tokenizer()  # Load your actual trained tokenizer here
model = load_model("pds_address_standardization_scourgify_model.keras")  # Load your trained model here
max_len = 50  # Replace with the actual max length used in training


def standardize_address(full_address):
    try:
        parsed_address = scourgify.normalize_address_record(full_address)
        formatted_address = f"{parsed_address['address_line_1']}, {parsed_address.get('city', '')}, {parsed_address.get('state', '')} {parsed_address.get('zip_code', '')}"
    except scourgify.AddressFormatError:
        formatted_address = full_address  # Fallback to raw address if parsing fails

    sequence = tokenizer.texts_to_sequences([formatted_address])
    sequence_padded = pad_sequences(sequence, maxlen=max_len, padding='post')
    predicted_seq = model.predict(sequence_padded)
    predicted_words = [tokenizer.index_word[i] for i in predicted_seq.argmax(axis=-1)[0] if i != 0]
    return ' '.join(predicted_words)


@app.route('/standardize_address', methods=['GET'])
def get_standardized_address():
    streetaddress = request.args.get('streetaddress')
    city = request.args.get('city')
    state = request.args.get('state')
    zipcode = request.args.get('zipcode')

    if not streetaddress or not city or not state or not zipcode:
        return jsonify({"error": "streetaddress, city, state, and zipcode parameters are required"}), 400

    full_address = f"{streetaddress}, {city}, {state} {zipcode}"
    standardized_address = standardize_address(full_address)
    return jsonify({"standardized_address": standardized_address})


if __name__ == '__main__':
    app.run(debug=True)
