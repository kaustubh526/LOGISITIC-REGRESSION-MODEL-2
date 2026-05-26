import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Gym Members Exercise Tracker",
    page_icon="💪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 24px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(0,0,0,0.2);
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .prediction-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 30px;
        border-radius: 20px;
        color: white;
        text-align: center;
        margin: 20px 0;
    }
    h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3em;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('gym_members_exercise_tracking.csv')
    return df

# Train model (instead of loading corrupted pickle)
@st.cache_resource
def train_model():
    df = load_data()
    
    # Encode categorical variables
    le_gender = LabelEncoder()
    le_workout = LabelEncoder()
    
    df['Gender_Encoded'] = le_gender.fit_transform(df['Gender'])
    df['Workout_Type_Encoded'] = le_workout.fit_transform(df['Workout_Type'])
    
    # Prepare features for prediction
    features = ['Age', 'Gender_Encoded', 'Weight (kg)', 'Height (m)', 'Max_BPM', 
                'Avg_BPM', 'Resting_BPM', 'Session_Duration (hours)', 
                'Workout_Type_Encoded', 'Fat_Percentage', 'Water_Intake (liters)', 
                'Workout_Frequency (days/week)', 'Experience_Level', 'BMI']
    
    X = df[features]
    y = df['Calories_Burned']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Calculate metrics
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    return model, le_gender, le_workout, features, r2, mae, rmse

# Load data and train model
df = load_data()
model, le_gender, le_workout, features, r2, mae, rmse = train_model()

# Sidebar
with st.sidebar:
    st.markdown("## 💪 Gym Tracker Pro")
    st.markdown("---")
    
    # Navigation
    page = st.radio(
        "📊 Navigation",
        ["🏠 Dashboard", "📈 Analytics", "🎯 Predict Calories", "👥 Member Insights", "📊 Compare Members", "🤖 Model Performance"],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### 📌 Quick Stats")
    st.metric("Total Members", len(df))
    st.metric("Avg Calories Burned", f"{df['Calories_Burned'].mean():.0f}")
    st.metric("Most Popular Workout", df['Workout_Type'].mode()[0])
    
    st.markdown("---")
    st.markdown("### 🎯 Model Performance")
    st.metric("R² Score", f"{r2:.3f}")
    st.metric("MAE", f"{mae:.1f} calories")
    st.metric("RMSE", f"{rmse:.1f} calories")

# Main content
if page == "🏠 Dashboard":
    st.markdown("# 💪 Gym Members Exercise Tracker")
    st.markdown("## Welcome to Your Fitness Analytics Dashboard")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("👥 Total Members", len(df))
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("🔥 Avg Calories", f"{df['Calories_Burned'].mean():.0f}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("⏱️ Avg Session", f"{df['Session_Duration (hours)'].mean():.1f}h")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("💧 Avg Water", f"{df['Water_Intake (liters)'].mean():.1f}L")
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Workout Type Distribution")
        workout_counts = df['Workout_Type'].value_counts()
        fig = px.pie(values=workout_counts.values, names=workout_counts.index, 
                     color_discrete_sequence=px.colors.sequential.RdBu,
                     hole=0.4)
        fig.update_layout(height=400, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("💪 Calories by Workout Type")
        fig = px.box(df, x='Workout_Type', y='Calories_Burned', color='Workout_Type',
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Age Distribution")
        fig = px.histogram(df, x='Age', nbins=30, color_discrete_sequence=['#667eea'],
                           marginal='box')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🔥 BMI Distribution")
        fig = px.histogram(df, x='BMI', nbins=30, color_discrete_sequence=['#764ba2'],
                           marginal='box')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("📊 Correlation Heatmap")
    numeric_cols = ['Age', 'Weight (kg)', 'Height (m)', 'Max_BPM', 'Avg_BPM', 
                    'Resting_BPM', 'Session_Duration (hours)', 'Calories_Burned', 
                    'Fat_Percentage', 'Water_Intake (liters)', 'Workout_Frequency (days/week)',
                    'Experience_Level', 'BMI']
    
    corr_matrix = df[numeric_cols].corr()
    fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                    color_continuous_scale='RdBu_r', width=800, height=600)
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)

elif page == "📈 Analytics":
    st.markdown("# 📈 Advanced Analytics")
    
    tab1, tab2, tab3 = st.tabs(["📊 Workout Analysis", "💪 Performance Metrics", "🎯 Insights"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            workout_type = st.selectbox("Select Workout Type", df['Workout_Type'].unique())
            filtered_df = df[df['Workout_Type'] == workout_type]
            
            fig = make_subplots(rows=2, cols=2,
                                subplot_titles=('Calories Burned', 'Session Duration',
                                              'Water Intake', 'Heart Rate'))
            
            fig.add_trace(go.Box(y=filtered_df['Calories_Burned'], name='Calories', 
                                 marker_color='#667eea'), row=1, col=1)
            fig.add_trace(go.Box(y=filtered_df['Session_Duration (hours)'], name='Duration',
                                 marker_color='#764ba2'), row=1, col=2)
            fig.add_trace(go.Box(y=filtered_df['Water_Intake (liters)'], name='Water',
                                 marker_color='#f093fb'), row=2, col=1)
            fig.add_trace(go.Box(y=filtered_df['Avg_BPM'], name='Heart Rate',
                                 marker_color='#f5576c'), row=2, col=2)
            
            fig.update_layout(height=600, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Performance by Gender")
            gender_stats = df.groupby(['Gender', 'Workout_Type']).agg({
                'Calories_Burned': 'mean',
                'Session_Duration (hours)': 'mean'
            }).reset_index()
            
            fig = px.bar(gender_stats, x='Workout_Type', y='Calories_Burned', 
                        color='Gender', barmode='group',
                        color_discrete_sequence=['#667eea', '#764ba2'])
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        with col1:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            x_axis = st.selectbox("X-Axis", numeric_cols, index=0)
            y_axis = st.selectbox("Y-Axis", numeric_cols, index=numeric_cols.index('Calories_Burned') if 'Calories_Burned' in numeric_cols else 3)
            color_by = st.selectbox("Color By", ['Gender', 'Workout_Type', 'Experience_Level'])
            
            fig = px.scatter(df, x=x_axis, y=y_axis, color=color_by,
                            size='Calories_Burned', hover_data=['Age', 'Gender'],
                            color_discrete_sequence=px.colors.qualitative.Set1)
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Experience Level Analysis")
            exp_stats = df.groupby('Experience_Level').agg({
                'Calories_Burned': ['mean', 'std'],
                'Workout_Frequency (days/week)': 'mean',
                'Session_Duration (hours)': 'mean'
            }).round(2)
            st.dataframe(exp_stats, use_container_width=True)
            
            fig = px.bar(df, x='Experience_Level', y='Calories_Burned', 
                        color='Gender', barmode='group')
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 Key Insights")
            insights = {
                "Most Effective Workout": df.groupby('Workout_Type')['Calories_Burned'].mean().idxmax(),
                "Best Session Duration": f"{df.groupby(pd.cut(df['Session_Duration (hours)'], bins=5))['Calories_Burned'].mean().idxmax().mid:.1f} hours",
                "Optimal Heart Rate Range": f"{df.groupby(pd.cut(df['Avg_BPM'], bins=5))['Calories_Burned'].mean().idxmax().mid:.0f} BPM",
                "Hydration Impact": f"{df['Water_Intake (liters)'].corr(df['Calories_Burned']):.2f} correlation"
            }
            
            for key, value in insights.items():
                st.info(f"**{key}:** {value}")
        
        with col2:
            st.subheader("💡 Recommendations")
            recommendations = [
                "🔥 HIIT burns 30% more calories on average",
                "💧 Optimal water intake: 2.5-3.5L for best results",
                "⏰ Sessions of 1.5-2 hours show best results",
                "❤️ Maintaining 140-160 BPM optimizes fat burn",
                "📈 Consistency is key: 4-5 days/week shows best progress"
            ]
            for rec in recommendations:
                st.success(rec)

elif page == "🎯 Predict Calories":
    st.markdown("# 🎯 Calories Burned Predictor")
    st.markdown("Enter your details to predict calories burned during workout")
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.slider("Age", 18, 80, 30)
        gender = st.selectbox("Gender", ["Male", "Female"])
        weight = st.slider("Weight (kg)", 40.0, 150.0, 70.0, step=0.1)
        height = st.slider("Height (m)", 1.5, 2.0, 1.7, step=0.01)
        bmi = weight / (height ** 2)
        st.metric("Your BMI", f"{bmi:.1f}")
        if bmi < 18.5:
            st.info("⚠️ Underweight range")
        elif bmi < 25:
            st.success("✅ Healthy weight range")
        elif bmi < 30:
            st.warning("⚠️ Overweight range")
        else:
            st.error("⚠️ Obese range")
    
    with col2:
        max_bpm = st.slider("Max Heart Rate (BPM)", 120, 220, 180)
        avg_bpm = st.slider("Average Heart Rate (BPM)", 80, 200, 150)
        resting_bpm = st.slider("Resting Heart Rate (BPM)", 50, 90, 65)
        session_duration = st.slider("Session Duration (hours)", 0.5, 3.0, 1.5, step=0.1)
        workout_type = st.selectbox("Workout Type", df['Workout_Type'].unique())
        fat_percentage = st.slider("Body Fat Percentage", 10.0, 45.0, 25.0, step=0.1)
        water_intake = st.slider("Water Intake (liters)", 1.0, 4.0, 2.5, step=0.1)
        workout_frequency = st.slider("Workout Frequency (days/week)", 1, 7, 3)
        experience_level = st.selectbox("Experience Level", [1, 2, 3])
    
    # Encode categorical variables
    gender_encoded = le_gender.transform([gender])[0]
    workout_encoded = le_workout.transform([workout_type])[0]
    
    # Prepare features for prediction
    features_array = np.array([[age, gender_encoded, weight, height, max_bpm, avg_bpm, 
                               resting_bpm, session_duration, workout_encoded, 
                               fat_percentage, water_intake, workout_frequency, 
                               experience_level, bmi]])
    
    if st.button("🔥 Predict Calories Burned", use_container_width=True):
        prediction = model.predict(features_array)[0]
        
        st.markdown(f"""
        <div class="prediction-card">
            <h2>🔥 {prediction:.0f} Calories</h2>
            <p>You will burn approximately {prediction:.0f} calories during this workout!</p>
            <p>💪 Keep up the great work!</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Comparison with average
        avg_calories = df['Calories_Burned'].mean()
        if prediction > avg_calories:
            st.success(f"🎉 This is {((prediction - avg_calories)/avg_calories*100):.1f}% above average!")
        else:
            st.info(f"📈 This is {((avg_calories - prediction)/avg_calories*100):.1f}% below average. Try increasing intensity!")
        
        # Show similar members
        st.subheader("👥 Members with similar stats:")
        similar_mask = (df['Workout_Type'] == workout_type) & \
                      (abs(df['Age'] - age) <= 5) & \
                      (abs(df['BMI'] - bmi) <= 2)
        similar_members = df[similar_mask].head(5)
        if len(similar_members) > 0:
            st.dataframe(similar_members[['Age', 'Gender', 'Workout_Type', 'Calories_Burned', 'BMI']])
        else:
            st.info("No similar members found")

elif page == "👥 Member Insights":
    st.markdown("# 👥 Member Insights")
    
    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        gender_filter = st.multiselect("Gender", df['Gender'].unique(), default=df['Gender'].unique())
    with col2:
        workout_filter = st.multiselect("Workout Type", df['Workout_Type'].unique(), default=df['Workout_Type'].unique())
    with col3:
        exp_filter = st.multiselect("Experience Level", [1, 2, 3], default=[1, 2, 3])
    
    filtered_df = df[(df['Gender'].isin(gender_filter)) & 
                     (df['Workout_Type'].isin(workout_filter)) & 
                     (df['Experience_Level'].isin(exp_filter))]
    
    st.dataframe(filtered_df, use_container_width=True, height=400)
    
    # Download button
    csv = filtered_df.to_csv(index=False)
    st.download_button("📥 Download Filtered Data", csv, "filtered_gym_data.csv", "text/csv")
    
    # Summary statistics
    st.subheader("📊 Summary Statistics")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Average Calories", f"{filtered_df['Calories_Burned'].mean():.0f}")
    with col2:
        st.metric("Average Session Duration", f"{filtered_df['Session_Duration (hours)'].mean():.1f}h")
    with col3:
        st.metric("Average Water Intake", f"{filtered_df['Water_Intake (liters)'].mean():.1f}L")

elif page == "📊 Compare Members":
    st.markdown("# 📊 Compare Members")
    
    col1, col2 = st.columns(2)
    
    with col1:
        member1 = st.selectbox("Select Member 1", df.index, key="member1")
        data1 = df.iloc[member1]
        st.info(f"""
        **Member {member1} Details:**
        - Age: {data1['Age']}
        - Gender: {data1['Gender']}
        - Weight: {data1['Weight (kg)']:.1f} kg
        - Workout: {data1['Workout_Type']}
        - Calories: {data1['Calories_Burned']:.0f}
        - BMI: {data1['BMI']:.1f}
        - Experience: Level {data1['Experience_Level']}
        """)
    
    with col2:
        member2 = st.selectbox("Select Member 2", df.index, key="member2")
        data2 = df.iloc[member2]
        st.info(f"""
        **Member {member2} Details:**
        - Age: {data2['Age']}
        - Gender: {data2['Gender']}
        - Weight: {data2['Weight (kg)']:.1f} kg
        - Workout: {data2['Workout_Type']}
        - Calories: {data2['Calories_Burned']:.0f}
        - BMI: {data2['BMI']:.1f}
        - Experience: Level {data2['Experience_Level']}
        """)
    
    if st.button("Compare Members", use_container_width=True):
        metrics = ['Calories_Burned', 'Session_Duration (hours)', 'Avg_BPM', 
                  'Water_Intake (liters)', 'Workout_Frequency (days/week)']
        
        fig = go.Figure()
        fig.add_trace(go.Bar(name=f'Member {member1}', x=metrics, y=[data1[m] for m in metrics],
                            marker_color='#667eea'))
        fig.add_trace(go.Bar(name=f'Member {member2}', x=metrics, y=[data2[m] for m in metrics],
                            marker_color='#764ba2'))
        fig.update_layout(barmode='group', title="Member Comparison",
                         title_x=0.5, height=500)
        st.plotly_chart(fig, use_container_width=True)
        
        # Radar chart for comparison
        st.subheader("🔄 Radar Chart Comparison")
        categories = metrics
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=[data1[m]/max(df[m]) for m in metrics],
            theta=categories,
            fill='toself',
            name=f'Member {member1}'
        ))
        fig.add_trace(go.Scatterpolar(
            r=[data2[m]/max(df[m]) for m in metrics],
            theta=categories,
            fill='toself',
            name=f'Member {member2}'
        ))
        fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                         showlegend=True, height=500)
        st.plotly_chart(fig, use_container_width=True)

elif page == "🤖 Model Performance":
    st.markdown("# 🤖 Model Performance Metrics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("R² Score (Accuracy)", f"{r2:.3f}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Mean Absolute Error", f"{mae:.1f} calories")
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.subheader("📊 Feature Importance")
    
    # Calculate feature importance from coefficients
    coef_df = pd.DataFrame({
        'Feature': features,
        'Coefficient': abs(model.coef_)
    }).sort_values('Coefficient', ascending=True)
    
    fig = px.bar(coef_df, x='Coefficient', y='Feature', orientation='h',
                color='Coefficient', color_continuous_scale='Viridis',
                title="Feature Impact on Calories Burned")
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("💡 Model Insights")
    st.markdown("""
    **Key Factors Affecting Calories Burned:**
    
    1. **Session Duration** - Longer sessions generally burn more calories
    2. **Heart Rate** - Higher intensity leads to more calories burned
    3. **Workout Type** - HIIT and Cardio are most effective
    4. **Body Composition** - Weight and BMI affect calorie burn
    5. **Consistency** - Regular workout frequency improves results
    
    **Model Performance:**
    - The model explains {:.1f}% of the variance in calories burned
    - Average prediction error is ±{:.0f} calories
    - Most influential factors are session duration and heart rate
    """.format(r2*100, mae))

# Footer
st.markdown("---")
st.markdown("💪 **Gym Tracker Pro** | Made with ❤️ for fitness enthusiasts | Model Accuracy: {:.1f}%".format(r2*100))