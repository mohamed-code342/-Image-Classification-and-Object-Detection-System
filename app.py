import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile
import os
import pandas as pd
import shutil 

MODEL_PATH = 'model.pt' 

st.set_page_config(
    page_title="YOLOv8 Object Detector", 
    layout="wide", 
    initial_sidebar_state="auto"
)

if 'detection_history' not in st.session_state:
    st.session_state['detection_history'] = []

def reset_page():
    st.session_state['detection_history'] = []
    cleanup_runs_folder()
    st.rerun()

def cleanup_runs_folder():
    """Deletes the runs directory to prevent caching issues."""
    runs_path = 'runs'
    if os.path.exists(runs_path):
        try:
            shutil.rmtree(runs_path)
        except Exception as e:
            st.warning(f"Could not fully clean up runs directory: {e}")

@st.cache_resource
def load_yolo_model(path):
    try:
        model = YOLO(path)
        st.success("✅ Model loaded successfully: model.pt")
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.stop() 

def main():
    st.title("Waste Classification and Detection System")
    st.markdown("Upload an image and receive instant classification results.")
    st.markdown("---")

    st.sidebar.title("App Options")
    if st.sidebar.button('🗑️ Reset & Clear History'):
        reset_page()
    st.sidebar.markdown("---")

    model = load_yolo_model(MODEL_PATH)
    
    uploaded_file = st.file_uploader(
        "Choose an image for detection...", 
        type=['jpg', 'jpeg', 'png', 'webp'] 
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.write("")
        
        with st.spinner('⏳ Analyzing image and running model...'):
            tmp_path = None
            try:
                file_extension = os.path.splitext(uploaded_file.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
                    image.save(tmp_file, format=image.format or 'JPEG')
                    tmp_path = tmp_file.name

                results = model.predict(source=tmp_path, save=True, save_conf=True, conf=0.25, verbose=False)
                
                if results and results[0].save_dir:
                    save_dir = results[0].save_dir
                    
                    image_files = [f for f in os.listdir(save_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
                    
                    if image_files:
                        saved_image_path = os.path.join(save_dir, image_files[0])
                        
                        st.success("✅ Detection successful!")
                        st.subheader("Analysis Results for Current Image")
                        
                        col1, col2 = st.columns(2)

                        with col1:
                            st.markdown("#### Original Image")
                            st.image(image, caption=f'Uploaded: {uploaded_file.name}', use_container_width=True) 
                        
                        with col2:
                            detected_image = Image.open(saved_image_path)
                            st.markdown("#### Detected Objects")
                            st.image(detected_image, caption='Image with Bounding Boxes', use_container_width=True)
                            
                        st.markdown("---")
                            
                        detections = results[0].boxes.data.tolist()
                        if detections:
                            class_names = model.names
                            
                            detected_classes_counts = {}
                            
                            for detection in detections:
                                class_index = int(detection[-1])
                                class_name = class_names.get(class_index, f"Class {class_index}")
                                detected_classes_counts[class_name] = detected_classes_counts.get(class_name, 0) + 1
                            
                            summary_entry = []
                            for obj_class, count in detected_classes_counts.items():
                                summary_entry.append({
                                    'Source File': uploaded_file.name,
                                    'Object Class': obj_class,
                                    'Count': count, 
                                })

                            st.session_state.detection_history.extend(summary_entry)

                        else:
                            st.info("No objects detected with the current confidence threshold (0.25).")
                    else:
                        st.error("Error: Could not find the resulting image file.")

            except Exception as e:
                st.error(f"⚠️ Processing Error: {e}")
                st.warning("Ensure all model dependencies (pyarrow, pandas, numpy) are installed.")
            
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)
                
                cleanup_runs_folder()

    else:
        st.info("⬆️ Please upload an image file (JPG, PNG, WEBP) to start the detection process.")

    st.markdown("---")

    if st.session_state.detection_history:
        st.header("📜 Cumulative Detection History")
        
        df_history = pd.DataFrame(st.session_state.detection_history)
        
        st.dataframe(df_history, use_container_width=True, hide_index=True)
    else:
        st.info("History log is empty. Upload an image to begin recording history.")

if __name__ == '__main__':
    main()