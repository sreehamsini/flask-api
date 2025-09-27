#!/usr/bin/env python3
"""
Credit Risk Classification API using PostgreSQL (Flask-RESTful)
"""

import os
import glob
import joblib
import pandas as pd
import psycopg2
import psycopg2.extras
import json
import logging
from flask import Flask, Response, request
from flask_restful import Api, Resource, reqparse
from typing import Dict, Optional, Tuple, List, Any
from collections import OrderedDict
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -------------------
# Config
# -------------------
DATABASE_URL = os.getenv('DATABASE_URL')
TABLE_NAME = "credit_risk_entities"

# -------------------
# Initialize Flask & API
# -------------------
app = Flask(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = True
api = Api(app)

# Global variables
model = None
model_info = None
label_encoder = None

# -------------------
# Database Helper
# -------------------

class DatabaseManager:
    def __init__(self, database_url: str):
        self.database_url = database_url
        self.connection = None
    
    def connect(self) -> bool:
        """Establish database connection"""
        try:
            self.connection = psycopg2.connect(self.database_url)
            logger.info("✓ Database connection established")
            return True
        except Exception as e:
            logger.error(f"❌ Database connection failed: {str(e)}")
            return False
    
    def disconnect(self):
        """Close database connection"""
        if self.connection:
            self.connection.close()
            logger.info("Database connection closed")
    
    def fetch_data(self, limit: int = 50) -> pd.DataFrame:
        """Fetch rows from PostgreSQL database"""
        try:
            if not self.connection or self.connection.closed:
                if not self.connect():
                    raise Exception("Could not establish database connection")
            
            cursor = self.connection.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
            cursor.execute(f"SELECT * FROM {TABLE_NAME} LIMIT %s", (limit,))
            rows = cursor.fetchall()
            cursor.close()
            
            if not rows:
                logger.warning("No data found in database")
                return pd.DataFrame()
            
            return pd.DataFrame([dict(row) for row in rows])
            
        except Exception as e:
            logger.error(f"Error fetching data: {str(e)}")
            return pd.DataFrame()

# Initialize database manager
db_manager = DatabaseManager(DATABASE_URL or "")

# -------------------
# Model Management
# -------------------

def load_model() -> bool:
    """Load the trained model and metadata"""
    global model, model_info, label_encoder
    
    try:
        # Search for model files with timestamp suffixes in current dir and attached_assets
        model_patterns = [
            "credit_risk_xgboost_model*.pkl",
            "credit_risk_model*.pkl", 
            "model.pkl"
        ]
        search_dirs = [".", "attached_assets/"]
        
        model_loaded = False
        model_file_used = None
        
        for pattern in model_patterns:
            for search_dir in search_dirs:
                model_files = glob.glob(os.path.join(search_dir, pattern))
                if model_files:
                    # Use the most recent file
                    model_file_used = max(model_files, key=os.path.getmtime)
                    model = joblib.load(model_file_used)
                    logger.info(f"✓ Loaded model from {model_file_used}")
                    model_loaded = True
                    break
            if model_loaded:
                break
        
        if not model_loaded:
            logger.warning("⚠️ No model file found - API will run in limited mode")
            # Create dummy model info for demonstration
            model_info = {
                'feature_names': ['age', 'income', 'credit_score', 'debt_ratio', 'employment_years'],
                'target_classes': ['Low', 'Medium', 'High'],
                'model_type': 'Credit Risk Classifier (Demo Mode)'
            }
            return False

        # Load label encoder if available (search for timestamped files)
        encoder_files = []
        for search_dir in search_dirs:
            encoder_files.extend(glob.glob(os.path.join(search_dir, "label_encoder*.pkl")))
        
        if encoder_files:
            encoder_file = max(encoder_files, key=os.path.getmtime)
            label_encoder = joblib.load(encoder_file)
            logger.info(f"✓ Loaded label encoder from {encoder_file}")
        
        # Load model info (search for timestamped files)
        info_files = []
        for search_dir in search_dirs:
            info_files.extend(glob.glob(os.path.join(search_dir, "model_info*.pkl")))
        
        if info_files:
            info_file = max(info_files, key=os.path.getmtime)
            model_info = joblib.load(info_file)
            logger.info(f"✓ Loaded model info from {info_file}")
        else:
            # Create default model info
            if model and hasattr(model, 'classes_'):
                target_classes = list(model.classes_)
            else:
                target_classes = ['High', 'Low', 'Medium']
            
            model_info = {
                'feature_names': [],
                'target_classes': target_classes,
                'model_type': 'Credit Risk Classifier'
            }
            
        return True
        
    except Exception as e:
        logger.error(f"❌ Error loading model: {str(e)}")
        # Set up demo mode
        model_info = {
            'feature_names': ['age', 'income', 'credit_score', 'debt_ratio', 'employment_years'],
            'target_classes': ['Low', 'Medium', 'High'],
            'model_type': 'Credit Risk Classifier (Demo Mode)'
        }
        return False

def get_feature_importance() -> Dict[str, float]:
    """Extract feature importance from model"""
    if model is None:
        return {}
        
    try:
        # Handle different model types
        if hasattr(model, 'named_steps') and model.named_steps:
            # Pipeline model
            classifier = model.named_steps.get('classifier')
            if classifier and hasattr(classifier, 'feature_importances_'):
                importances = classifier.feature_importances_
                preprocessor = model.named_steps.get('preprocessor')
                if preprocessor and hasattr(preprocessor, 'get_feature_names_out'):
                    feature_names = preprocessor.get_feature_names_out()
                else:
                    feature_names = model_info.get('feature_names', [f"feature_{i}" for i in range(len(importances))]) if model_info else [f"feature_{i}" for i in range(len(importances))]
            else:
                return {}
        elif hasattr(model, 'feature_importances_'):
            # Direct model with feature importance
            importances = model.feature_importances_
            feature_names = model_info.get('feature_names', [f"feature_{i}" for i in range(len(importances))]) if model_info else [f"feature_{i}" for i in range(len(importances))]
        else:
            return {}
        
        # Filter and sort feature importance
        importance_dict = {name: round(float(imp) * 100, 2) 
                          for name, imp in zip(feature_names, importances) 
                          if imp > 0.0001}
        
        return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
        
    except Exception as e:
        logger.warning(f"Could not extract feature importance: {e}")
        return {}

def validate_input_data(data: Dict) -> Tuple[bool, str]:
    """Validate input data"""
    if not isinstance(data, dict):
        return False, "Input must be JSON object"
        
    if not data:
        return False, "Input cannot be empty"
        
    if model_info and model_info.get("feature_names"):
        required_features = set(model_info["feature_names"])
        provided_features = set(data.keys())
        missing = required_features - provided_features
        
        if missing:
            return False, f"Missing required features: {list(missing)}"
    
    return True, "Valid"

# -------------------
# API Resources
# -------------------

class Health(Resource):
    def get(self):
        """Health check endpoint with system status"""
        try:
            # Try to fetch sample data
            df = db_manager.fetch_data(limit=10)
            
            if not df.empty:
                input_features = [c for c in df.columns if c != 'risk_bucket']
                output_features = df['risk_bucket'].unique().tolist() if 'risk_bucket' in df.columns else []
            else:
                # Use model info if available
                input_features = model_info.get('feature_names', []) if model_info else []
                output_features = model_info.get('target_classes', []) if model_info else []
                
        except Exception as e:
            logger.error(f"Error in health check: {e}")
            input_features = model_info.get('feature_names', []) if model_info else []
            output_features = model_info.get('target_classes', []) if model_info else []

        feature_importance = get_feature_importance()

        payload = OrderedDict([
            ("status", "healthy"),
            ("api_info", {
                "name": "Credit Risk Classification API", 
                "version": "1.0",
                "description": "ML-powered credit risk assessment API"
            }),
            ("model_status", {
                "loaded": model is not None,
                "type": model_info.get("model_type", "Unknown") if model_info else "Unknown"
            }),
            ("database_status", {
                "connected": db_manager.connection is not None and not db_manager.connection.closed,
                "table": TABLE_NAME
            }),
            ("input_features", input_features),
            ("output_features", output_features),
            ("feature_importance", feature_importance)
        ])

        return Response(json.dumps(payload, indent=2), mimetype="application/json")

class ModelInfo(Resource):
    def get(self):
        """Get detailed model information"""
        if model is None:
            payload = OrderedDict([
                ("error", "Model not loaded"),
                ("demo_mode", True),
                ("available_features", model_info.get('feature_names', []) if model_info else []),
                ("target_classes", model_info.get('target_classes', []) if model_info else [])
            ])
            return Response(json.dumps(payload, indent=2), mimetype="application/json", status=200)
        
        feature_importance = get_feature_importance()
        
        payload = OrderedDict([
            ("model_details", {
                "model_type": model_info.get("model_type", "Classifier") if model_info else "Classifier",
                "target_classes": model_info.get("target_classes", []) if model_info else [],
                "feature_count": len(model_info.get("feature_names", [])) if model_info else 0
            }),
            ("feature_importance", feature_importance),
            ("model_loaded", True)
        ])
        
        return Response(json.dumps(payload, indent=2), mimetype="application/json")

class Predict(Resource):
    def post(self):
        """Single prediction endpoint"""
        if model is None:
            return Response(
                json.dumps({"error": "Model not loaded - running in demo mode"}), 
                mimetype="application/json", 
                status=503
            )
        
        try:
            data = request.get_json()
            if not data:
                return Response(
                    json.dumps({"error": "No JSON data provided"}), 
                    mimetype="application/json", 
                    status=400
                )
            
            valid, msg = validate_input_data(data)
            if not valid:
                return Response(
                    json.dumps({"error": msg}), 
                    mimetype="application/json", 
                    status=400
                )
            
            # Make prediction
            df = pd.DataFrame([data])
            pred_enc = model.predict(df)[0]
            
            # Convert prediction if label encoder exists
            if label_encoder is not None:
                prediction = label_encoder.inverse_transform([pred_enc])[0]
            else:
                prediction = str(pred_enc)

            payload = OrderedDict([
                ("prediction", prediction),
                ("confidence", "N/A"),  # Add confidence if available
                ("input_used", data)
            ])
            
            return Response(json.dumps(payload, indent=2), mimetype="application/json")
            
        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            return Response(
                json.dumps({"error": f"Prediction failed: {str(e)}"}), 
                mimetype="application/json", 
                status=500
            )

class PredictBatch(Resource):
    def post(self):
        """Batch prediction endpoint"""
        if model is None:
            return Response(
                json.dumps({"error": "Model not loaded - running in demo mode"}), 
                mimetype="application/json", 
                status=503
            )
        
        try:
            data = request.get_json()
            if not data or 'records' not in data:
                return Response(
                    json.dumps({"error": "Provide records in JSON format: {'records': [...]}"}), 
                    mimetype="application/json", 
                    status=400
                )
            
            records = data['records']
            if not isinstance(records, list) or not records:
                return Response(
                    json.dumps({"error": "Records must be a non-empty list"}), 
                    mimetype="application/json", 
                    status=400
                )
            
            # Make batch predictions
            df = pd.DataFrame(records)
            preds = model.predict(df)
            
            # Convert predictions if label encoder exists
            if label_encoder is not None:
                preds = label_encoder.inverse_transform(preds)
            
            results = [{"record": r, "prediction": str(p)} for r, p in zip(records, preds)]

            payload = OrderedDict([
                ("batch_predictions", results),
                ("total_predictions", len(results))
            ])
            
            return Response(json.dumps(payload, indent=2), mimetype="application/json")
            
        except Exception as e:
            logger.error(f"Batch prediction error: {str(e)}")
            return Response(
                json.dumps({"error": f"Batch prediction failed: {str(e)}"}), 
                mimetype="application/json", 
                status=500
            )

# -------------------
# Register Routes
# -------------------
api.add_resource(Health, "/")
api.add_resource(ModelInfo, "/model/info")
api.add_resource(Predict, "/predict")
api.add_resource(PredictBatch, "/predict/batch")

# -------------------
# Application Setup
# -------------------
def initialize_app():
    """Initialize application components"""
    logger.info("🚀 Initializing Credit Risk API...")
    
    # Check for required environment variables
    if not DATABASE_URL:
        logger.error("❌ DATABASE_URL environment variable is required")
        raise ValueError("DATABASE_URL environment variable must be set")
    
    # Load model
    model_loaded = load_model()
    if model_loaded:
        logger.info("✓ Model loaded successfully")
    else:
        logger.warning("⚠️ Running in demo mode - no model loaded")
    
    # Test database connection
    if db_manager.connect():
        logger.info("✓ Database connection verified")
    else:
        logger.error("❌ Database connection failed - cannot start application")
        raise Exception("Failed to establish database connection")

# -------------------
# Main
# -------------------
if __name__ == "__main__":
    initialize_app()
    logger.info("🌟 Starting Flask Credit Risk API on port 5000...")
    app.run(host="0.0.0.0", port=5000, debug=os.getenv("FLASK_DEBUG") == "1")