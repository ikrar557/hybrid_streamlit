#!/usr/bin/env python3
"""
Test script to verify the application works correctly
"""

import sys
import os
from pathlib import Path

def test_imports():
    """Test if all modules can be imported"""
    print("🔍 Testing imports...")
    
    try:
        # Add app directory to path
        app_dir = Path(__file__).parent / "app"
        sys.path.insert(0, str(app_dir))
        
        # Test main imports
        import config
        print("✅ config imported")
        
        from utils.model_handler import ModelHandler
        print("✅ ModelHandler imported")
        
        from utils.data_handler import DataHandler
        print("✅ DataHandler imported")
        
        from utils.ui_helpers import create_sidebar_navigation
        print("✅ UI helpers imported")
        
        # Test page imports
        from pages.single_prediction import show_single_prediction_page
        print("✅ Single prediction page imported")
        
        from pages.batch_prediction import show_batch_prediction_page
        print("✅ Batch prediction page imported")
        
        from pages.trend_analysis import show_trend_analysis_page
        print("✅ Trend analysis page imported")
        
        from pages.about_model import show_about_model_page
        print("✅ About model page imported")
        
        return True
        
    except Exception as e:
        print(f"❌ Import error: {e}")
        return False

def test_model_loading():
    """Test if model can be loaded"""
    print("\n🤖 Testing model loading...")
    
    try:
        # Add app directory to path
        app_dir = Path(__file__).parent / "app"
        sys.path.insert(0, str(app_dir))
        
        from utils.model_handler import ModelHandler
        
        model_handler = ModelHandler()
        
        if model_handler.is_model_ready():
            print("✅ Model loaded successfully")
            
            # Test performance metrics
            performance = model_handler.get_performance_metrics()
            if performance:
                print("✅ Performance metrics available")
                if 'hybrid' in performance:
                    r2_score = performance['hybrid'].get('r2', 0)
                else:
                    r2_score = performance.get('r2', 0)
                print(f"📊 R² Score: {r2_score:.4f}")
            else:
                print("⚠️ Performance metrics not available")
            
            return True
        else:
            print("❌ Model not ready")
            return False
            
    except Exception as e:
        print(f"❌ Model loading error: {e}")
        return False

def test_data_handler():
    """Test data handler functionality"""
    print("\n📊 Testing data handler...")
    
    try:
        # Add app directory to path
        app_dir = Path(__file__).parent / "app"
        sys.path.insert(0, str(app_dir))
        
        from utils.data_handler import DataHandler
        
        data_handler = DataHandler()
        
        # Test product mappings
        products = data_handler.unique_products
        if products:
            print(f"✅ Products available: {len(products)} items")
            print(f"📦 Sample products: {list(products.keys())[:3]}")
        else:
            print("⚠️ No products available")
        
        # Test customer mappings
        customers = data_handler.unique_customers
        if customers:
            print(f"✅ Customers available: {len(customers)} items")
            print(f"👥 Sample customers: {list(customers.keys())[:3]}")
        else:
            print("⚠️ No customers available")
        
        # Test price range
        min_price, max_price = data_handler.get_price_range()
        print(f"💰 Price range: {min_price:.2f} to {max_price:.2f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Data handler error: {e}")
        return False

def test_prediction():
    """Test a simple prediction"""
    print("\n🎯 Testing prediction...")
    
    try:
        # Add app directory to path
        app_dir = Path(__file__).parent / "app"
        sys.path.insert(0, str(app_dir))
        
        from utils.model_handler import ModelHandler
        from utils.data_handler import DataHandler
        
        model_handler = ModelHandler()
        data_handler = DataHandler()
        
        if not model_handler.is_model_ready():
            print("❌ Model not ready for prediction")
            return False
        
        # Create sample input
        sample_input = {
            'BULAN': 6,
            'HARI': 3,
            'NAMA BARANG': list(data_handler.unique_products.values())[0],
            'NAMA CUSTOMER': list(data_handler.unique_customers.values())[0],
            'SALES': 3,
            'HARGA': 0.1
        }
        
        # Make prediction
        hybrid_pred, rf_pred, svm_pred = model_handler.predict_single(sample_input)
        
        print("✅ Prediction successful!")
        print(f"🎯 Hybrid: {hybrid_pred:.4f}")
        print(f"🌳 RF: {rf_pred:.4f}")
        print(f"⚙️ SVM: {svm_pred:.4f}")
        
        # Test real value conversion
        real_quantity = data_handler.denormalize_quantity(hybrid_pred)
        print(f"📊 Real quantity: {real_quantity} units")
        
        return True
        
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 TESTING HYBRID RF + SVM SALES PREDICTION APP")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Model Loading Test", test_model_loading),
        ("Data Handler Test", test_data_handler),
        ("Prediction Test", test_prediction)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n🔬 Running {test_name}...")
        if test_func():
            passed += 1
            print(f"✅ {test_name} PASSED")
        else:
            print(f"❌ {test_name} FAILED")
    
    print("\n" + "=" * 50)
    print(f"📊 TEST RESULTS: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED! App is ready to use.")
        print("\n🚀 To launch the app:")
        print("   python launch_app.py")
        print("   OR")
        print("   cd app && streamlit run main.py")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        
        if passed >= 2:  # If at least imports and model loading work
            print("\n💡 You can still try launching the app:")
            print("   cd app && streamlit run main.py")

if __name__ == "__main__":
    main()