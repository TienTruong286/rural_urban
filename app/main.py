import streamlit as st
import pickle
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import os


def load_data():
    """
    Load rural and urban data
    """
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        rural_path = os.path.join(script_dir, "..", "data", "rural.csv")
        urban_path = os.path.join(script_dir, "..", "data", "urban.csv")
        
        rural_data = pd.read_csv(rural_path)
        urban_data = pd.read_csv(urban_path)
        
        return rural_data, urban_data
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None


def load_model(location_type):
    """
    Load the appropriate model based on location type
    """
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        prefix = location_type.lower()
        
        model_path = os.path.join(script_dir, "..", "model", f"{prefix}_model.pkl")
        scaler_path = os.path.join(script_dir, "..", "model", f"{prefix}_scaler.pkl")
        features_path = os.path.join(script_dir, "..", "model", f"{prefix}_features.pkl")
        metadata_path = os.path.join(script_dir, "..", "model", f"{prefix}_metadata.pkl")
        
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        
        with open(features_path, 'rb') as f:
            feature_columns = pickle.load(f)
        
        # Load metadata if available
        metadata = None
        if os.path.exists(metadata_path):
            with open(metadata_path, 'rb') as f:
                metadata = pickle.load(f)
        
        return model, scaler, feature_columns, metadata
    except FileNotFoundError:
        st.error(f"⚠️ {location_type} model files not found. Please train the model first by running model/train_model.py")
        return None, None, None, None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None, None


def add_sidebar():
    """
    Create sidebar with input sliders
    """
    st.sidebar.header("🎯 Input Features")
    
    # Location type selection
    location_type = st.sidebar.selectbox(
        "📍 Location Type",
        options=["Rural", "Urban"],
        help="Select whether this is a rural or urban area"
    )
    
    rural_data, urban_data = load_data()
    
    if rural_data is None or urban_data is None:
        st.sidebar.error("Could not load data")
        return {}, location_type
    
    # Select appropriate dataset
    data = rural_data if location_type == "Rural" else urban_data
    
    # Load features for this location type
    _, _, feature_columns, metadata = load_model(location_type)
    
    if feature_columns is None:
        st.sidebar.warning(f"Model not loaded. Using all available features.")
        # Use all numeric columns except excluded ones
        exclude_cols = ['GEO_ID', 'Profile', 'RUCC', 'LSD']
        feature_columns = [col for col in data.select_dtypes(include=[np.number]).columns 
                          if col not in exclude_cols]
    
    input_dict = {}
    
    st.sidebar.markdown("---")
    st.sidebar.subheader(f"📊 {location_type} Area Features")
    
    if metadata:
        st.sidebar.info(f"🤖 Algorithm: {metadata.get('algorithm', 'N/A')}\n\n"
                       f"📈 Features: {metadata.get('n_features', len(feature_columns))}\n\n"
                       f"🎯 Profiles: {metadata.get('n_classes', 'N/A')}")
    
    st.sidebar.caption("*RUCC and LSD excluded from prediction*")
    st.sidebar.markdown("---")
    
    # Create sliders for each feature
    for col in feature_columns:
        if col in data.columns:
            min_val = float(data[col].min())
            max_val = float(data[col].max())
            mean_val = float(data[col].mean())
            
            # Format column name for display
            display_name = col.replace('_', ' ').title()
            
            input_dict[col] = st.sidebar.slider(
                display_name,
                min_value=min_val,
                max_value=max_val,
                value=mean_val,
                help=f"Range: {min_val:.2f} - {max_val:.2f}"
            )
    
    return input_dict, location_type


def create_radar_chart(input_dict, location_type):
    """
    Create radar chart for feature visualization
    """
    # Select top 10 features for visualization
    features_to_plot = list(input_dict.keys())[:10]
    
    # Get data for normalization
    rural_data, urban_data = load_data()
    data = rural_data if location_type == "Rural" else urban_data
    
    normalized_values = []
    
    for feature in features_to_plot:
        val = input_dict[feature]
        min_val = data[feature].min()
        max_val = data[feature].max()
        normalized = (val - min_val) / (max_val - min_val) if max_val > min_val else 0.5
        normalized_values.append(normalized)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=normalized_values,
        theta=[f.replace('_', ' ').title() for f in features_to_plot],
        fill='toself',
        name='Current Values',
        line_color='#1f77b4',
        fillcolor='rgba(31, 119, 180, 0.3)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        ),
        showlegend=True,
        title=f"{location_type} Area Feature Profile",
        height=500,
        template='plotly_white'
    )
    
    return fig


def create_probability_chart(prediction_proba, profile_labels):
    """
    Create a bar chart showing probabilities for each profile
    """
    fig = go.Figure()
    
    colors = px.colors.qualitative.Set3[:len(profile_labels)]
    
    fig.add_trace(go.Bar(
        x=profile_labels,
        y=prediction_proba[0] * 100,
        marker_color=colors,
        text=[f'{val:.1f}%' for val in prediction_proba[0] * 100],
        textposition='outside',
        name='Probability'
    ))
    
    fig.update_layout(
        title="Profile Prediction Probabilities",
        xaxis_title="Profile",
        yaxis_title="Probability (%)",
        yaxis_range=[0, 105],
        height=400,
        template='plotly_white',
        showlegend=False
    )
    
    return fig


def get_profile_description(profile, location_type):
    """
    Get description for each profile
    Only Profile 5 (rural) and Profile 3 (urban) show vulnerability feedback
    """
    if location_type == "Rural":
        if profile == 5:
            return "High Vulnerability"
        else:
            return f"Rural Profile {profile}"
    else:  # Urban
        if profile == 3:
            return "High Vulnerability"
        else:
            return f"Urban Profile {profile}"


def add_predictions(input_dict, location_type):
    """
    Make and display predictions
    """
    model, scaler, feature_columns, metadata = load_model(location_type)
    
    if model is None or scaler is None:
        return
    
    # Prepare input array in correct feature order
    try:
        input_array = np.array([[input_dict[col] for col in feature_columns]])
    except KeyError as e:
        st.error(f"Missing feature: {e}")
        return
    
    # Scale the input
    input_array_scaled = scaler.transform(input_array)
    
    # Make prediction
    prediction = model.predict(input_array_scaled)
    prediction_proba = model.predict_proba(input_array_scaled)
    
    predicted_profile = prediction[0]
    confidence = prediction_proba[0][predicted_profile - 1] * 100  # Adjust for 1-indexed profiles
    
    st.markdown("## 🎯 Profile Prediction Results")
    st.markdown("---")
    
    # Main prediction display
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Determine color and icon - only red for profile 5 (rural) or profile 3 (urban)
        if location_type == "Rural":
            if predicted_profile == 5:
                color = "#dc3545"  # Red
                icon = "🔴"
            else:
                color = "#2196F3"  # Blue - neutral
                icon = "📊"
        else:  # Urban
            if predicted_profile == 3:
                color = "#dc3545"  # Red
                icon = "🔴"
            else:
                color = "#2196F3"  # Blue - neutral
                icon = "📊"
        
        st.markdown(
            f"""
            <div style="background: linear-gradient(135deg, {color}22 0%, {color}11 100%); 
                        padding: 30px; border-radius: 15px; border-left: 6px solid {color};">
                <h1 style="color: {color}; margin: 0; font-size: 3em;">{icon} Profile {predicted_profile}</h1>
                <p style="color: {color}; margin-top: 10px; font-size: 1.2em; font-weight: 500;">
                    {get_profile_description(predicted_profile, location_type)}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    with col2:
        st.metric(
            label="Prediction Confidence",
            value=f"{confidence:.1f}%",
            delta=f"{location_type} Model"
        )
        
        if metadata:
            st.caption(f"Algorithm: {metadata.get('algorithm', 'N/A')}")
    
    st.markdown("")
    
    # Probability visualization
    st.markdown("### 📊 All Profile Probabilities")
    
    # Get all unique profiles from data
    rural_data, urban_data = load_data()
    data = rural_data if location_type == "Rural" else urban_data
    all_profiles = sorted(data['Profile'].unique())
    profile_labels = [f"Profile {p}" for p in all_profiles]
    
    # Create probability chart
    prob_chart = create_probability_chart(prediction_proba, profile_labels)
    st.plotly_chart(prob_chart, use_container_width=True)
    
    # Detailed probability table
    with st.expander("📋 Detailed Probability Breakdown"):
        prob_df = pd.DataFrame({
            'Profile': profile_labels,
            'Probability': [f"{p*100:.2f}%" for p in prediction_proba[0]],
            'Description': [get_profile_description(p, location_type) for p in all_profiles]
        })
        st.dataframe(prob_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Model info and disclaimer
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(
            f"""
            <div style="background-color: #e7f3ff; padding: 15px; border-radius: 8px; 
                        border-left: 4px solid #2196F3;">
                <p style="margin: 0; color: #1976D2;">
                    <strong>ℹ️ Model Information</strong><br>
                    • Location: {location_type}<br>
                    • Total Profiles: {len(all_profiles)}<br>
                    • Features Used: {len(feature_columns)}<br>
                    • Algorithm: Random Forest
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    with col2:
        st.markdown(
            """
            <div style="background-color: #fff3cd; padding: 15px; border-radius: 8px; 
                        border-left: 4px solid #ffc107;">
                <p style="margin: 0; color: #856404;">
                    <strong>⚠️ Important Note</strong><br>
                    This prediction should be used as a decision support tool 
                    in combination with expert judgment and local knowledge.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )


def main():
    st.set_page_config(
        page_title="Rural/Urban Profile Predictor",
        page_icon="🏘️",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS
    st.markdown("""
        <style>
        .main {
            padding: 2rem;
        }
        h1 {
            color: #2c3e50;
            padding-bottom: 1rem;
        }
        .stMetric {
            background-color: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Title and description
    st.title("🏘️ Rural/Urban Profile Prediction System")
    st.markdown("""
    This application uses **Random Forest machine learning models** to predict demographic and 
    socioeconomic profiles for rural and urban areas based on multiple features.
    
    **Model Architecture:**
    - 🌾 **Rural Model**: Predicts among 5 distinct rural profiles
    - 🏙️ **Urban Model**: Predicts among 3 distinct urban profiles  
    - 🤖 **Algorithm**: Random Forest Classifier (200 trees)
    - 📊 **Separate Training**: Each model optimized for its specific context
    
    **How to Use:**
    1. Select your location type (Rural/Urban) in the sidebar
    2. Adjust the feature sliders to match your area's characteristics
    3. View the predicted profile and confidence scores
    """)
    
    st.markdown("---")
    
    # Get user inputs
    input_data, location_type = add_sidebar()
    
    if not input_data:
        st.warning("⚠️ Please adjust the input features in the sidebar to get predictions.")
        st.info("💡 The default values are set to the mean of each feature from the training data.")
        return
    
    # Main content area
    col1, col2 = st.columns([1.5, 1])
    
    with col1:
        # Predictions section
        add_predictions(input_data, location_type)
    
    with col2:
        # Visualization section
        st.markdown("### 📈 Feature Profile Visualization")
        st.markdown(f"*Top 10 features for {location_type} areas (normalized)*")
        radar_chart = create_radar_chart(input_data, location_type)
        st.plotly_chart(radar_chart, use_container_width=True)
        
        # Feature summary
        st.caption(f"Total features in model: {len(input_data)}")
        st.caption("Excluded: RUCC, LSD, GEO_ID, Profile")
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style="text-align: center; color: #666; padding: 20px;">
            <p>Built with Streamlit • Random Forest ML • Multi-class Classification</p>
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()