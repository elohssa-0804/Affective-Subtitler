import streamlit as st
import os
import tempfile
import pandas as pd
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from io import BytesIO
import utils

st.set_page_config(page_title="Affective Subtitler", layout="wide")

st.title("🎭 Affective Subtitler")
st.markdown("### Generate Subtitles with Emotion Recognition")

# 1. Input Section
st.sidebar.header("1. Upload File")
uploaded_file = st.sidebar.file_uploader("Upload Audio/Video", type=["wav", "mp3", "mp4"])

st.sidebar.header("2. Model Settings")
ser_model_option = st.sidebar.selectbox(
    "Select SER Model",
    (
        "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
        "superb/wav2vec2-base-superb-er",
        "xmj2002/hubert-base-ch-speech-emotion-recognition"
    ),
    index=0,
    help="Choose the emotion recognition model. 'xmj2002' is recommended for Chinese audio."
)

asr_model_option = st.sidebar.selectbox(
    "Select ASR Model (Whisper)",
    ("base", "small", "medium", "large-v2"),
    index=0,
    help="Larger models are more accurate but slower. 'medium' or 'large-v2' is recommended for Chinese."
)

if uploaded_file is not None:
    # Save uploaded file to a temporary file
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1])
    tfile.write(uploaded_file.read())
    tfile.close()
    
    file_path = tfile.name
    
    st.sidebar.success(f"File uploaded: {uploaded_file.name}")
    
    # Play Audio
    st.audio(uploaded_file)
    
    if st.sidebar.button("Start Analysis"):
        with st.spinner("Analyzing audio... This may take a while (ASR + SER)..."):
            try:
                # Run the pipeline
                results = utils.process_audio_pipeline(file_path, ser_model_name=ser_model_option, asr_model_name=asr_model_option)
                
                # Store results in session state to persist
                st.session_state['results'] = results
                st.success("Analysis Complete!")
                
            except Exception as e:
                st.error(f"An error occurred: {e}")
                # Clean up temp file
                os.unlink(file_path)

    # 2. Visualization & Output Section
    if 'results' in st.session_state:
        results = st.session_state['results']
        
        # Prepare data for visualization
        df = pd.DataFrame(results)
        
        # Create three columns for better layout
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            st.subheader("2. Emotion Timeline")
            if not df.empty:
                # Create a scatter plot showing emotion confidence over time
                fig = px.scatter(
                    df, 
                    x="start", 
                    y="confidence", 
                    color="emotion", 
                    size="confidence", 
                    hover_data=["text"],
                    title="Emotion Timeline",
                    labels={"start": "Time (s)", "confidence": "Confidence Score"}
                )
                st.plotly_chart(fig, width='stretch')
            else:
                st.info("No speech segments detected.")
        
        with col2:
            st.subheader("Emotion Distribution")
            if not df.empty:
                # Pie Chart for emotion percentages
                emotion_counts = df['emotion'].value_counts().reset_index()
                emotion_counts.columns = ['emotion', 'count']
                fig_pie = px.pie(
                    emotion_counts, 
                    values='count', 
                    names='emotion',
                    title="Overall Emotion %"
                )
                st.plotly_chart(fig_pie, width='stretch')
            else:
                st.info("No data")
        
        
        with col3:
            st.subheader("📊 Content Emotion Word Frequency")
            st.caption("⚠️ **Note:** This analysis aggregates content across all speakers and shows the most frequent keywords when specific emotions occur.")
            
            if not df.empty:
                # Get word frequency analysis
                word_freq_data = utils.analyze_emotion_word_frequency(results, top_n=10)
                
                # DEBUG: Show all detected emotions
                unique_emotions = df['emotion'].unique().tolist()
                st.caption(f"Detected: {', '.join(unique_emotions)}")
                
                # Create tabs for each emotion
                if word_freq_data:
                    # Sort emotions by count (most common first)
                    emotion_counts = df['emotion'].str.lower().value_counts()
                    sorted_emotions = [e for e in emotion_counts.index if e in word_freq_data and word_freq_data[e]]
                    
                    if sorted_emotions:
                        tabs = st.tabs([f"{e.capitalize()} ({emotion_counts[e]})" for e in sorted_emotions])
                        
                        for tab, emotion in zip(tabs, sorted_emotions):
                            with tab:
                                top_words = word_freq_data[emotion]
                                
                                if top_words:
                                    # Display Top 10 list
                                    st.markdown("**Top 10 Words:**")
                                    for rank, (word, count) in enumerate(top_words, 1):
                                        st.write(f"{rank}. **{word}** (Count: {count})")
                                    
                                    # Generate Word Cloud for this emotion
                                    emotion_text = ' '.join([word for word, _ in top_words for _ in range(int(count))])
                                    
                                    if emotion_text.strip():
                                        # Find Chinese font
                                        font_path = None
                                        possible_fonts = [
                                            'font/NotoSansTC-Regular.ttf'
                                            '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
                                            '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
                                            '/System/Library/Fonts/PingFang.ttc',
                                            'C:\\Windows\\Fonts\\msyh.ttc',
                                        ]
                                        for font in possible_fonts:
                                            if os.path.exists(font):
                                                font_path = font
                                                break
                                        
                                        wc_params = {
                                            'width': 350,
                                            'height': 250,
                                            'background_color': 'white',
                                            'colormap': 'Blues' if emotion in ['sad', 'fear', 'neutral'] else 'Reds',
                                        }
                                        if font_path:
                                            wc_params['font_path'] = font_path
                                        
                                        wordcloud = WordCloud(**wc_params).generate(emotion_text)
                                        
                                        fig_wc, ax = plt.subplots(figsize=(4, 3))
                                        ax.imshow(wordcloud, interpolation='bilinear')
                                        ax.axis('off')
                                        st.pyplot(fig_wc)
                                        plt.close(fig_wc)
                                else:
                                    st.info("No words after filtering")
            else:
                st.info("No data")

        # Transcript section (full width below visualizations)
        st.subheader("3. Transcript & Subtitles")
        
        col_download, col_transcript = st.columns([1, 3])
        
        with col_download:
            # Generate SRT
            srt_content = utils.generate_srt(results)
            
            # Download Button
            st.download_button(
                label="📥 Download .SRT File",
                data=srt_content,
                file_name=f"{os.path.splitext(uploaded_file.name)[0]}_emotion.srt",
                mime="text/plain"
            )
        
        with col_transcript:
            # Display Transcript
            st.markdown("#### Transcript Preview")
            for item in results:
                emotion_key = item['emotion'].lower().strip()
                emotion_color = {
                    "happy": "green",
                    "sad": "blue",
                    "angry": "red",
                    "neutral": "grey",
                    "calm": "grey",
                    "fear": "violet",
                    "fearful": "violet",
                    "disgust": "violet",
                    "surprised": "orange",
                    "surprise": "orange"
                }.get(emotion_key, "grey")
                
                st.markdown(
                    f"**[{utils.format_timestamp(item['start'])}]** "
                    f":{emotion_color}[[{item['emotion'].upper()}]] "
                    f"{item['text']}"
                )

else:
    st.info("Please upload an audio or video file to begin.")

# Cleanup logic could be added here or handled by OS temp cleaning
