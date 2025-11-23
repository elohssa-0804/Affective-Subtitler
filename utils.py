import whisperx
import librosa
import torch
import numpy as np
from transformers import pipeline
from collections import Counter
import jieba
import datetime
import gc

# Cache for multiple models
ser_pipelines = {}

def load_ser_model(model_name="ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"):
    global ser_pipelines
    if model_name not in ser_pipelines:
        device = 0 if torch.cuda.is_available() else -1
        print(f"Loading SER model: {model_name} on device {device}...")
        # Using the audio-classification pipeline
        # Set top_k=None to get all scores
        ser_pipelines[model_name] = pipeline("audio-classification", model=model_name, device=device, top_k=None)
    return ser_pipelines[model_name]

def transcribe_with_whisperx(file_path, model_name="base"):
    """
    Transcribes audio using WhisperX with word-level alignment.
    NOTE: Using CPU mode to avoid cuDNN compatibility issues with torch 2.8.0
    """
    # Force CPU mode to bypass cuDNN crash
    device = "cpu"
    compute_type = "int8"  # CPU-compatible compute type
    
    print(f"Loading WhisperX model: {model_name} on {device} ({compute_type})...")
    print("Note: Using CPU mode for WhisperX to avoid cuDNN compatibility issues")
    
    # 1. Transcribe with original whisper (batched)
    model = whisperx.load_model(model_name, device, compute_type=compute_type)
    audio = whisperx.load_audio(file_path)
    result = model.transcribe(audio, batch_size=16)
    
    # Explicitly delete model to free memory
    del model
    gc.collect()
    
    # 2. Align whisper output
    language_code = result["language"]
    print(f"Detected language: {language_code}")
    
    print("Loading alignment model...")
    model_a, metadata = whisperx.load_align_model(language_code=language_code, device=device)
    
    print("Aligning segments...")
    result_aligned = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=True)
    
    # Explicitly delete alignment model
    del model_a
    gc.collect()
        
    return result_aligned["segments"]

def refine_chinese_segments(segments, max_chars=18, max_gap=0.25):
    """
    Refines Chinese segments by splitting them at:
    1. Punctuation marks
    2. Significant pauses (silence > max_gap)
    3. Maximum character length (max_chars)
    """
    refined_segments = []
    punctuation = set(['，', '。', '！', '？', '；', '：', ',', '.', '!', '?', ';', ':'])
    
    for segment in segments:
        if 'words' not in segment:
            refined_segments.append(segment)
            continue
            
        words = segment['words']
        if not words:
            continue
            
        # Preprocess words to split mixed punctuation/text (e.g. "，我是" -> "，", "我是")
        # This fixes the issue where punctuation attached to the next sentence pulls the next sentence into the previous segment.
        processed_words = []
        for word_info in words:
            word_text = word_info.get('word', '')
            chars = word_info.get('chars', [])
            
            # Check if we need to split: contains punctuation and has character data
            has_punc = any(p in word_text for p in punctuation)
            
            if has_punc and len(word_text) > 1 and chars:
                current_chunk_chars = []
                current_type = None # 'punc' or 'text'
                
                for char_info in chars:
                    c = char_info.get('char', '')
                    is_c_punc = c in punctuation
                    c_type = 'punc' if is_c_punc else 'text'
                    
                    if current_type is None:
                        current_type = c_type
                        current_chunk_chars.append(char_info)
                    elif c_type == current_type:
                        current_chunk_chars.append(char_info)
                    else:
                        # Type switched, finalize current chunk
                        chunk_text = "".join([c.get('char', '') for c in current_chunk_chars])
                        if not chunk_text: continue
                        
                        chunk_start = current_chunk_chars[0].get('start', word_info.get('start'))
                        chunk_end = current_chunk_chars[-1].get('end', word_info.get('end'))
                        
                        new_word = {
                            'word': chunk_text,
                            'start': chunk_start,
                            'end': chunk_end,
                            'score': word_info.get('score', 0),
                            'chars': current_chunk_chars
                        }
                        processed_words.append(new_word)
                        
                        # Start new chunk
                        current_chunk_chars = [char_info]
                        current_type = c_type
                
                # Append last chunk
                if current_chunk_chars:
                    chunk_text = "".join([c.get('char', '') for c in current_chunk_chars])
                    if chunk_text:
                        chunk_start = current_chunk_chars[0].get('start', word_info.get('start'))
                        chunk_end = current_chunk_chars[-1].get('end', word_info.get('end'))
                        
                        new_word = {
                            'word': chunk_text,
                            'start': chunk_start,
                            'end': chunk_end,
                            'score': word_info.get('score', 0),
                            'chars': current_chunk_chars
                        }
                        processed_words.append(new_word)
            else:
                processed_words.append(word_info)
        
        words = processed_words
            
        current_segment_words = []
        # Start of the new sub-segment
        current_start = words[0]['start'] if 'start' in words[0] else segment['start']
        
        for i, word_info in enumerate(words):
            if 'word' not in word_info:
                continue
                
            word_text = word_info['word']
            
            # Check for gap BEFORE adding this word (if not the first word)
            if current_segment_words:
                last_word_end = current_segment_words[-1].get('end', 0)
                this_word_start = word_info.get('start', last_word_end)
                gap = this_word_start - last_word_end
                
                # Split if gap is too large
                if gap > max_gap:
                    # Finalize current segment
                    text_content = "".join([w['word'] for w in current_segment_words])
                    new_segment = {
                        'start': current_start,
                        'end': last_word_end,
                        'text': text_content,
                        'words': current_segment_words
                    }
                    refined_segments.append(new_segment)
                    
                    # Reset
                    current_segment_words = []
                    current_start = this_word_start
            
            # Add word to current buffer
            current_segment_words.append(word_info)
            current_text_len = sum(len(w['word']) for w in current_segment_words)
            
            # Check conditions to split AFTER this word
            
            # 1. Punctuation
            has_punc = any(p in word_text for p in punctuation)
            
            # 2. Length limit (only if we have enough content)
            is_too_long = current_text_len >= max_chars
            
            if has_punc or is_too_long:
                # Calculate end time
                current_end = word_info.get('end', segment['end'])
                
                # Construct new segment
                text_content = "".join([w['word'] for w in current_segment_words])
                
                new_segment = {
                    'start': current_start,
                    'end': current_end,
                    'text': text_content,
                    'words': current_segment_words
                }
                refined_segments.append(new_segment)
                
                # Reset for next segment
                current_segment_words = []
                # Next start is start of next word (if exists)
                if i < len(words) - 1:
                    current_start = words[i+1].get('start', current_end)
                else:
                    current_start = current_end
        
        # Append any remaining words
        if current_segment_words:
            text_content = "".join([w['word'] for w in current_segment_words])
            current_end = current_segment_words[-1].get('end', segment['end'])
                
            new_segment = {
                'start': current_start,
                'end': current_end,
                'text': text_content,
                'words': current_segment_words
            }
            refined_segments.append(new_segment)
            
    return refined_segments

def analyze_emotion(audio_segment, sr, model_name="ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"):
    """
    Analyzes emotion of a raw audio segment with post-processing.
    """
    # Short segment handling
    duration = len(audio_segment) / sr
    if duration < 0.5:
        return "neutral", 0.0

    pipe = load_ser_model(model_name)
    
    # Pipeline prediction
    # Ensure 16k
    if sr != 16000:
         # This might be redundant if we load at 16k, but good for safety
         pass 

    prediction = pipe({"array": audio_segment, "sampling_rate": 16000})
    
    # Post-processing logic
    # prediction is list of dicts sorted by score desc
    top1 = prediction[0]
    top2 = prediction[1]
    
    emotion = top1['label']
    confidence = top1['score']
    
    # Heuristic: if top 2 are close (< 5%), favor high arousal
    if (top1['score'] - top2['score']) < 0.05:
        # Normalize to lowercase for comparison
        high_arousal = ["happy", "angry", "fear", "surprise", "joy", "anger", "surprised"]
        top1_lower = top1['label'].lower().strip()
        top2_lower = top2['label'].lower().strip()
        
        if top2_lower in high_arousal and top1_lower not in high_arousal:
            emotion = top2['label']
            confidence = top2['score']
            print(f"Tie-breaker: Switched {top1['label']} -> {top2['label']}")
            
    return emotion, confidence

text_emotion_pipelines = {}

def load_text_emotion_model(lang="en"):
    global text_emotion_pipelines
    if lang not in text_emotion_pipelines:
        device = 0 if torch.cuda.is_available() else -1
        if lang == "zh":
            model_name = "Johnson8187/Chinese-Emotion"
        else:
            model_name = "j-hartmann/emotion-english-distilroberta-base"
            
        print(f"Loading Text Emotion model: {model_name} on device {device}...")
        text_emotion_pipelines[lang] = pipeline("text-classification", model=model_name, device=device, top_k=None)
    return text_emotion_pipelines[lang]

def analyze_emotion_audio_scores(audio_segment, sr, model_name="ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"):
    """
    Returns raw scores for audio emotion.
    """
    duration = len(audio_segment) / sr
    if duration < 0.5:
        return {}

    pipe = load_ser_model(model_name)
    prediction = pipe({"array": audio_segment, "sampling_rate": 16000})
    
    # Convert to dict {label: score}
    scores = {}
    
    # Check if using Chinese model
    if "xmj2002" in model_name:
        # Mapping: 0: angry, 1: fear, 2: happy, 3: neutral, 4: sad, 5: surprise
        label_map = {
            "LABEL_0": "angry",
            "LABEL_1": "fearful",
            "LABEL_2": "happy",
            "LABEL_3": "neutral",
            "LABEL_4": "sad",
            "LABEL_5": "surprised"
        }
        for item in prediction:
            label = label_map.get(item['label'], "neutral")
            scores[label] = item['score']
    else:
        # Default English model
        scores = {item['label'].lower().strip(): item['score'] for item in prediction}
        
    return scores

def analyze_emotion_text_scores(text, lang="en"):
    """
    Returns raw scores for text emotion.
    """
    if not text or not text.strip():
        return {}
        
    pipe = load_text_emotion_model(lang)
    # Truncate if too long (model limit usually 512 tokens)
    # Simple char limit for safety
    if len(text) > 1000:
        text = text[:1000]
        
    prediction = pipe(text)
    # prediction is [[{'label': '...', 'score': ...}, ...]]
    
    scores = {}
    if prediction and len(prediction) > 0:
        for item in prediction[0]:
            label = item['label']
            score = item['score']
            
            # Map labels
            if lang == "zh":
                # Mapping for Johnson8187/Chinese-Emotion
                # 0: Neutral, 1: Concerned, 2: Happy, 3: Angry, 4: Sad, 5: Questioning, 6: Surprised, 7: Disgusted
                label_map = {
                    "LABEL_0": "neutral",
                    "LABEL_1": "fearful", # Concerned -> Fearful
                    "LABEL_2": "happy",
                    "LABEL_3": "angry",
                    "LABEL_4": "sad",
                    "LABEL_5": "neutral", # Questioning -> Neutral
                    "LABEL_6": "surprised",
                    "LABEL_7": "disgust"
                }
                mapped_label = label_map.get(label, "neutral")
            else:
                # Mapping for j-hartmann/emotion-english-distilroberta-base
                # anger, disgust, fear, joy, neutral, sadness, surprise
                label_map = {
                    "anger": "angry",
                    "joy": "happy",
                    "sadness": "sad",
                    "fear": "fearful",
                    "surprise": "surprised"
                }
                mapped_label = label_map.get(label.lower(), label.lower())
            
            # Sum scores if multiple labels map to same emotion (e.g. Questioning -> Neutral)
            scores[mapped_label] = scores.get(mapped_label, 0.0) + score
            
    return scores

def fuse_emotion_scores(audio_scores, text_scores, alpha=0.3):
    """
    Fuse audio and text scores.
    alpha: Weight for text (0.0 to 1.0). 0.3 means 30% text, 70% audio.
    """
    # All possible emotions
    all_emotions = set(audio_scores.keys()) | set(text_scores.keys())
    
    final_scores = {}
    for emotion in all_emotions:
        a_score = audio_scores.get(emotion, 0.0)
        t_score = text_scores.get(emotion, 0.0)
        
        # Weighted sum
        final_scores[emotion] = a_score * (1 - alpha) + t_score * alpha
        
    # Find max
    if not final_scores:
        return "neutral", 0.0
        
    best_emotion = max(final_scores, key=final_scores.get)
    best_score = final_scores[best_emotion]
    
    return best_emotion, best_score

def process_audio_pipeline(file_path, ser_model_name="ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition", asr_model_name="base", alpha=0.3):
    """
    Full pipeline: WhisperX ASR -> Slicing -> SER -> Merge
    alpha: Weight for text emotion (0.0 = Audio Only, 1.0 = Text Only)
    """
    # 1. ASR (WhisperX)
    print(f"Starting ASR (WhisperX) with model {asr_model_name}...")
    segments = transcribe_with_whisperx(file_path, model_name=asr_model_name)
    
    # Detect language
    detected_lang = "en"
    if segments and len(segments) > 0:
        if any("\u4e00" <= c <= "\u9fff" for c in segments[0]['text']):
            detected_lang = "zh"
    
    print(f"Detected language: {detected_lang}")

    # Refine segmentation for Chinese
    if detected_lang == "zh":
        print("Refining Chinese segments...")
        segments = refine_chinese_segments(segments)

    # Select SER model based on language
    if detected_lang == "zh":
        current_ser_model = "xmj2002/hubert-base-ch-speech-emotion-recognition"
    else:
        current_ser_model = ser_model_name # Default English model
        
    print(f"Selected SER Model: {current_ser_model}")

    # 2. Load Audio for Slicing
    print(f"Loading audio for SER...")
    y, sr = librosa.load(file_path, sr=16000)
    
    results = []
    
    print(f"Starting SER (Audio + Text, Dynamic Fusion) on segments...")
    
    # Pre-load text model
    load_text_emotion_model(detected_lang)
    
    for i, segment in enumerate(segments):
        start_time = segment['start']
        end_time = segment['end']
        text = segment['text']
        
        # Context Window
        prev_text = segments[i-1]['text'] if i > 0 else ""
        next_text = segments[i+1]['text'] if i < len(segments) - 1 else ""
        context_text = f"{prev_text} {text} {next_text}".strip()
        
        # Audio Slicing
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        
        if end_sample - start_sample < 160: # 0.01s threshold (very low)
             # Just skip extremely short empty segments
             continue

        audio_slice = y[start_sample:end_sample]
        
        # 3. SER (Audio)
        try:
            audio_scores = analyze_emotion_audio_scores(audio_slice, sr, model_name=current_ser_model)
        except Exception as e:
            print(f"Error in Audio SER: {e}")
            audio_scores = {}

        # 4. SER (Text)
        try:
            text_scores = analyze_emotion_text_scores(context_text, lang=detected_lang)
        except Exception as e:
            print(f"Error in Text SER: {e}")
            text_scores = {}
            
        # 5. Dynamic Fusion
        # Calculate confidence of audio model
        if audio_scores:
            top_audio_conf = max(audio_scores.values())
        else:
            top_audio_conf = 0.0
            
        # If audio is uncertain (< 0.6), rely more on text
        # Dynamic alpha: 
        # If audio conf is high (0.9), alpha -> 0.2 (mostly audio)
        # If audio conf is low (0.4), alpha -> 0.6 (mostly text)
        
        # Linear interpolation: 
        # conf 1.0 -> alpha 0.2
        # conf 0.0 -> alpha 0.7
        dynamic_alpha = 0.7 - (0.5 * top_audio_conf)
        dynamic_alpha = max(0.1, min(0.8, dynamic_alpha))
        
        # Override if alpha was passed explicitly (for testing) - but here we want improvement
        # We can just use dynamic_alpha as the default strategy
        
        final_emotion, final_confidence = fuse_emotion_scores(audio_scores, text_scores, alpha=dynamic_alpha)
            
        results.append({
            "start": start_time,
            "end": end_time,
            "text": text,
            "emotion": final_emotion,
            "confidence": final_confidence
        })
        
    return results

def format_timestamp(seconds):
    """
    Formats seconds into SRT timestamp format: HH:MM:SS,mmm
    """
    td = datetime.timedelta(seconds=seconds)
    hours, remainder = divmod(td.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    milliseconds = int((td.microseconds / 1000))
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"

def analyze_emotion_word_frequency(results, top_n=10):
    """
    Analyze word frequency per emotion with Chinese and English support.
    
    Args:
        results: List of dictionaries containing 'text', 'emotion', 'start', 'end'
        top_n: Number of top words to return per emotion (default: 10)
    
    Returns:
        Dictionary of {emotion: [(word, count), ...]} with top N words per emotion
    """
    # Comprehensive stop words for Chinese and English
    chinese_stop_words = set([
        '的', '了', '是', '我', '你', '他', '她', '它', '在', '有', '和', '就', '不',
        '人', '都', '一', '一個', '一个', '上', '下', '来', '去', '着', '过', '到', '说',
        '对', '为', '这', '那', '中', '个', '能', '好', '也', '会', '还', '要', '被',
        '从', '与', '及', '於', '于', '但', '很', '么', '吗', '呢', '吧', '啊', '哦',
        '嗯', '啦', '吗', '哪', '呀', '呢', '嘛', '喔', '哩', '哦', '所', '因', '于'
    ])
    
    english_stop_words = set([
        'the', 'is', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'as', 'that', 'this', 'it', 'be', 'are', 'was',
        'were', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
        'could', 'should', 'can', 'may', 'might', 'i', 'you', 'he', 'she', 'we', 'they',
        'my', 'your', 'his', 'her', 'its', 'our', 'their', 'me', 'him', 'them', 'us',
        'what', 'which', 'who', 'when', 'where', 'why', 'how', 'so', 'than', 'too',
        'just', 'if', 'about', 'into', 'through', 'during', 'before', 'after', 'above',
        'below', 'between', 'under', 'again', 'further', 'then', 'once', 'here', 'there',
        'all', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no',
        'only', 'own', 'same', 'than', 'very', 'well', 'um', 'uh', 'oh', 'yeah', 'yes',
        'no', 'okay', 'ok', 'like', 'know', 'think', 'mean', 'get', 'got', 'going'
    ])
    
    all_stop_words = chinese_stop_words | english_stop_words
    
    # Group text by emotion
    emotion_texts = {}
    for item in results:
        emotion = item['emotion'].lower().strip()
        text = item['text']
        
        if emotion not in emotion_texts:
            emotion_texts[emotion] = []
        emotion_texts[emotion].append(text)
    
    # Analyze word frequency for each emotion
    emotion_word_freq = {}
    
    for emotion, texts in emotion_texts.items():
        # Combine all text for this emotion
        combined_text = ' '.join(texts)
        
        # Tokenize using jieba for Chinese + English
        words = jieba.lcut(combined_text)
        
        # Filter: remove stop words, single characters (except important ones), and punctuation
        filtered_words = []
        for word in words:
            word_lower = word.lower().strip()
            # Skip if empty, stop word, or just punctuation
            if (word_lower and 
                word_lower not in all_stop_words and 
                not all(c in '，。！？；：""''（）【】《》、,,..!?;:\'"()[]<>/\\-_=+*&^%$#@~`' for c in word) and
                len(word) > 1):  # Keep words longer than 1 character
                filtered_words.append(word)
        
        # Count frequencies
        word_counts = Counter(filtered_words)
        
        # Get top N most common words
        emotion_word_freq[emotion] = word_counts.most_common(top_n)
    
    return emotion_word_freq

def generate_srt(results):
    """
    Generates SRT content from the processed results.
    """
    srt_content = ""
    for i, item in enumerate(results):
        start_str = format_timestamp(item['start'])
        end_str = format_timestamp(item['end'])
        emotion_tag = f"[{item['emotion'].upper()}]"
        text = item['text'].strip()
        
        srt_content += f"{i+1}\n"
        srt_content += f"{start_str} --> {end_str}\n"
        srt_content += f"{emotion_tag} {text}\n\n"
        
    return srt_content
