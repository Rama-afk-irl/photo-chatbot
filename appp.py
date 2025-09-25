import streamlit as st
import cv2
import google.generativeai as genai
from deepface import DeepFace
import os
import numpy as np
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="Photo Emotion Chatbot", page_icon="📸")
st.title("📸 Photo Emotion Chatbot")

api_key = os.getenv("GOOGLE_API_KEY")
if api_key:
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel('gemini-1.5-flash')
else:
    st.error("Google Gemini API Key not found. Please check your .env file.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

def get_ai_response(chat_history):
    try:
        gemini_history = []
        for msg in chat_history:
            content = msg.get("content", "")
            role = 'model' if msg['role'] == 'assistant' else 'user'
            gemini_history.append({'role': role, 'parts': [content]})
        
        *conversation_history, new_prompt = gemini_history
        chat = model.start_chat(history=conversation_history)
        structured_prompt = f"""
        You are an AI assistant that provides a single, short, empathetic response based on a user's emotion, which is provided in the last message.
        Do not ask questions. Do not analyze the photo. Keep your response to one sentence.

        Example Input: The user just took a photo and seems to be feeling happy.
        Example Output: It's wonderful to see you looking so happy!

        Input: {new_prompt['parts'][0]}
        Output:
        """

        response = chat.send_message(structured_prompt)
        return response.text.strip()
    except Exception as e:
        return f"Could not get an AI response: {e}"

def analyze_emotion(image_array):
    try:
        results = DeepFace.analyze(image_array, actions=['emotion'], enforce_detection=False, detector_backend='opencv')
        if isinstance(results, list) and len(results) > 0:
            return results[0]['dominant_emotion']
        else:
            return "Unknown"
    except Exception as e:
        return "Error"

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if "image" in message:
            st.markdown(message["content"])
            st.image(message["image"], channels="BGR", width=200)
        else:
            st.markdown(message["content"])

if len(st.session_state.messages) == 0:
    st.write("---")
    picture = st.camera_input("Take a photo to start the conversation...", key="camera_photo")
    if picture:
        bytes_data = picture.getvalue()
        cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)

        st.session_state.messages.append({"role": "user", "content": "I just took this photo.", "image": cv2_img})
        
        with st.spinner("Analyzing your emotion..."):
            emotion = analyze_emotion(cv2_img)

        bot_message = ""
        if emotion not in ["Unknown", "Error"]:
            initial_prompt = f"The user just took a photo and seems to be feeling {emotion}."
            temp_history = [{"role": "user", "content": initial_prompt}]
            bot_response = get_ai_response(temp_history)
            bot_message = f"Based on your photo, you seem to be feeling **{emotion}**. {bot_response}"
        elif emotion == "Unknown":
            bot_message = "I couldn't detect a face in that photo. Please try again!"
        else:
            bot_message = "Sorry, an error occurred during analysis."
            
        st.session_state.messages.append({"role": "assistant", "content": bot_message})
        del st.session_state["camera_photo"]
        st.rerun()

if len(st.session_state.messages) > 0:
    if prompt := st.chat_input("What's on your mind?"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.spinner("Thinking..."):
            response = get_ai_response(st.session_state.messages)
        
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()