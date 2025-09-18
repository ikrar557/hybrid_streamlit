"""
Model handling utilities for loading and prediction
"""

import pickle
import pandas as pd
import numpy as np
import streamlit as st
from pathlib import Path
import sys
import os

# Add parent directory to path for imports
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

import config
MODEL_FILE = config.MODEL_FILE
PERFORMANCE_FILE = config.PERFORMANCE_FILE

class ModelHandler:
    """
    Handles model loading and prediction operations
    """
    
    def __init__(self):
        self.model_components = None
        self.performance_metrics = None
        self.is_loaded = False
        
        self.load_model()
        self.load_performance()
    
    def load_model(self):
        """Load the trained hybrid model"""
        try:
            # Try to load from models directory first
            if MODEL_FILE.exists():
                model_path = MODEL_FILE
            else:
                # Fallback to root directory
                model_path = Path(__file__).parent.parent.parent / "hybrid_rf_svm_model.pkl"
            
            with open(model_path, 'rb') as f:
                self.model_components = pickle.load(f)
            
            self.rf_model = self.model_components['rf_model']
            self.svm_model = self.model_components['svm_model']
            self.hybrid_model = self.model_components['hybrid_model']
            self.scaler = self.model_components['scaler']
            self.feature_columns = self.model_components['feature_columns']
            
            self.is_loaded = True
            st.success("✅ Model berhasil dimuat!")
            
        except FileNotFoundError:
            st.error("❌ File model tidak ditemukan. Pastikan model telah dilatih dan disimpan.")
            self.is_loaded = False
        except Exception as e:
            st.error(f"❌ Error loading model: {e}")
            self.is_loaded = False
    
    def load_performance(self):
        """Load model performance metrics"""
        try:
            # Try to load from models directory first
            if PERFORMANCE_FILE.exists():
                perf_path = PERFORMANCE_FILE
            else:
                # Fallback to root directory
                perf_path = Path(__file__).parent.parent.parent / "model_performance.pkl"
            
            with open(perf_path, 'rb') as f:
                self.performance_metrics = pickle.load(f)
                
        except FileNotFoundError:
            st.warning("⚠️ File performa model tidak ditemukan.")
        except Exception as e:
            st.warning(f"⚠️ Error loading performance: {e}")
    
    def predict_single(self, input_data):
        """
        Make prediction for single input
        
        Args:
            input_data (dict): Dictionary with feature values
            
        Returns:
            tuple: (hybrid_pred, rf_pred, svm_pred)
        """
        if not self.is_loaded:
            raise Exception("Model belum dimuat dengan benar")
        
        try:
            # Convert input to DataFrame
            df = pd.DataFrame([input_data])
            
            # Ensure correct column order
            df = df[self.feature_columns]
            
            # Scale the input
            input_scaled = self.scaler.transform(df)
            
            # Get predictions from base models
            rf_pred = self.rf_model.predict(input_scaled)
            svm_pred = self.svm_model.predict(input_scaled)
            
            # Combine predictions for hybrid model
            combined_pred = np.column_stack((rf_pred, svm_pred))
            
            # Get final hybrid prediction
            hybrid_pred = self.hybrid_model.predict(combined_pred)
            
            return hybrid_pred[0], rf_pred[0], svm_pred[0]
            
        except Exception as e:
            raise Exception(f"Error dalam prediksi: {e}")
    
    def predict_batch(self, df):
        """
        Make predictions for batch data
        
        Args:
            df (pd.DataFrame): DataFrame with feature columns
            
        Returns:
            tuple: (hybrid_predictions, rf_predictions, svm_predictions)
        """
        if not self.is_loaded:
            raise Exception("Model belum dimuat dengan benar")
        
        try:
            # Validate columns
            missing_cols = [col for col in self.feature_columns if col not in df.columns]
            if missing_cols:
                raise Exception(f"Kolom yang hilang: {missing_cols}")
            
            # Select and order columns correctly
            input_data = df[self.feature_columns]
            
            # Scale the input
            input_scaled = self.scaler.transform(input_data)
            
            # Get predictions from base models
            rf_pred = self.rf_model.predict(input_scaled)
            svm_pred = self.svm_model.predict(input_scaled)
            
            # Combine predictions for hybrid model
            combined_pred = np.column_stack((rf_pred, svm_pred))
            
            # Get final hybrid predictions
            hybrid_pred = self.hybrid_model.predict(combined_pred)
            
            return hybrid_pred, rf_pred, svm_pred
            
        except Exception as e:
            raise Exception(f"Error dalam prediksi batch: {e}")
    
    def get_feature_importance(self):
        """Get feature importance from Random Forest model"""
        if not self.is_loaded:
            return None
        
        try:
            importance = self.rf_model.feature_importances_
            feature_importance = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            return feature_importance
            
        except Exception as e:
            st.error(f"Error getting feature importance: {e}")
            return None
    
    def get_model_info(self):
        """Get model information and parameters"""
        if not self.is_loaded:
            return None
        
        info = {
            'rf_params': self.rf_model.get_params(),
            'svm_params': self.svm_model.get_params(),
            'hybrid_params': self.hybrid_model.get_params(),
            'feature_columns': self.feature_columns,
            'n_features': len(self.feature_columns)
        }
        
        return info
    
    def get_performance_metrics(self):
        """Get model performance metrics"""
        return self.performance_metrics
    
    def is_model_ready(self):
        """Check if model is ready for predictions"""
        return self.is_loaded and self.model_components is not None