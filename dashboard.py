import customtkinter as ctk
import joblib
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw
import os
from tkinter import messagebox

# Set appearance mode and color theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

class FoodNutritionPredictor:
    def __init__(self, root):
        self.root = root
        self.root.title("Food Nutrition Predictor")
        self.root.geometry("600x750")
        self.root.resizable(False, False)
        
        # Load the trained model
        self.model = None
        self.feature_columns = None
        self.load_model()
        
        # Create GUI elements
        self.create_widgets()
        
    def load_model(self):
        """Load the trained model and feature columns"""
        try:
            model_path = 'random_forest_calories_model.pkl'
            feature_columns_path = 'feature_columns.pkl'
            
            if not os.path.exists(model_path):
                error_msg = f"Error: {model_path} not found.\n\nPlease run the training script (app.py) first to generate the model files."
                messagebox.showerror("Model Not Found", error_msg)
                print(error_msg)
                self.model = None
                return
                
            self.model = joblib.load(model_path)
            self.feature_columns = joblib.load(feature_columns_path)
            print("✓ Model loaded successfully!")
            messagebox.showinfo("Success", "Model loaded successfully!")
            
        except Exception as e:
            error_msg = f"Error loading model: {str(e)}"
            messagebox.showerror("Model Loading Error", error_msg)
            print(error_msg)
            self.model = None
    
    def create_widgets(self):
        """Create all GUI widgets"""
        
        # Main frame with padding
        main_frame = ctk.CTkFrame(self.root, fg_color="#1a1a1a")
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Title Label
        title_label = ctk.CTkLabel(
            main_frame,
            text="Food Nutrition Predictor",
            font=("Helvetica", 32, "bold"),
            text_color="#ffffff"
        )
        title_label.pack(pady=(0, 30))
        
        # Subtitle
        subtitle_label = ctk.CTkLabel(
            main_frame,
            text="Predict calorie content based on nutritional values",
            font=("Helvetica", 14),
            text_color="#a0a0a0"
        )
        subtitle_label.pack(pady=(0, 25))
        
        # Divider
        divider1 = ctk.CTkFrame(main_frame, fg_color="#333333", height=2)
        divider1.pack(fill="x", pady=(0, 25))
        
        # Input fields section
        input_section = ctk.CTkFrame(main_frame, fg_color="transparent")
        input_section.pack(fill="x", pady=(0, 25))
        
        # Protein input
        protein_label = ctk.CTkLabel(
            input_section,
            text="Protein (g):",
            font=("Helvetica", 13, "bold"),
            text_color="#ffffff"
        )
        protein_label.pack(anchor="w", pady=(10, 5))
        
        self.protein_entry = ctk.CTkEntry(
            input_section,
            placeholder_text="Enter protein value",
            height=40,
            font=("Helvetica", 12),
            fg_color="#2a2a2a",
            border_color="#555555",
            text_color="#ffffff"
        )
        self.protein_entry.pack(fill="x", pady=(0, 15))
        
        # Carbohydrates input
        carbs_label = ctk.CTkLabel(
            input_section,
            text="Carbohydrates (g):",
            font=("Helvetica", 13, "bold"),
            text_color="#ffffff"
        )
        carbs_label.pack(anchor="w", pady=(10, 5))
        
        self.carbs_entry = ctk.CTkEntry(
            input_section,
            placeholder_text="Enter carbohydrates value",
            height=40,
            font=("Helvetica", 12),
            fg_color="#2a2a2a",
            border_color="#555555",
            text_color="#ffffff"
        )
        self.carbs_entry.pack(fill="x", pady=(0, 15))
        
        # Fats input
        fat_label = ctk.CTkLabel(
            input_section,
            text="Fats (g):",
            font=("Helvetica", 13, "bold"),
            text_color="#ffffff"
        )
        fat_label.pack(anchor="w", pady=(10, 5))
        
        self.fat_entry = ctk.CTkEntry(
            input_section,
            placeholder_text="Enter fats value",
            height=40,
            font=("Helvetica", 12),
            fg_color="#2a2a2a",
            border_color="#555555",
            text_color="#ffffff"
        )
        self.fat_entry.pack(fill="x", pady=(0, 15))
        
        # Divider
        divider2 = ctk.CTkFrame(main_frame, fg_color="#333333", height=2)
        divider2.pack(fill="x", pady=(0, 25))
        
        # Predict button
        self.predict_button = ctk.CTkButton(
            main_frame,
            text="Predict Calories",
            command=self.predict_nutrition,
            height=45,
            font=("Helvetica", 14, "bold"),
            fg_color="#0084ff",
            hover_color="#0066cc",
            text_color="#ffffff",
            cursor="hand2"
        )
        self.predict_button.pack(fill="x", pady=(0, 25))
        
        # Divider
        divider3 = ctk.CTkFrame(main_frame, fg_color="#333333", height=2)
        divider3.pack(fill="x", pady=(0, 25))
        
        # Result section
        result_label = ctk.CTkLabel(
            main_frame,
            text="Prediction Result",
            font=("Helvetica", 14, "bold"),
            text_color="#a0a0a0"
        )
        result_label.pack(anchor="w", pady=(0, 10))
        
        # Result frame
        result_frame = ctk.CTkFrame(
            main_frame,
            fg_color="#2a2a2a",
            border_color="#0084ff",
            border_width=2,
            corner_radius=10
        )
        result_frame.pack(fill="x", pady=(0, 15))
        
        # Predicted calories display
        self.result_display = ctk.CTkLabel(
            result_frame,
            text="Enter values and click 'Predict Calories'",
            font=("Helvetica", 16, "bold"),
            text_color="#0084ff",
            wraplength=500
        )
        self.result_display.pack(pady=30, padx=20)
        
        # Info section
        info_frame = ctk.CTkFrame(main_frame, fg_color="#2a2a2a", corner_radius=8)
        info_frame.pack(fill="x", pady=(0, 10))
        
        info_text = ctk.CTkLabel(
            info_frame,
            text="💡 Tip: Enter nutritional values for a food item to predict its calorie content.",
            font=("Helvetica", 11),
            text_color="#a0a0a0",
            wraplength=500,
            justify="left"
        )
        info_text.pack(pady=15, padx=15)
        
    def predict_nutrition(self):
        """Predict calories from nutritional input values with comprehensive error handling"""
        # Check if model is loaded
        if self.model is None:
            messagebox.showerror(
                "Model Error",
                "Model not loaded!\n\nPlease run the training script (app.py) first to generate the model files."
            )
            return
        
        # Get input values from entry boxes
        protein_str = self.protein_entry.get().strip()
        carbs_str = self.carbs_entry.get().strip()
        fat_str = self.fat_entry.get().strip()
        
        # Check for empty inputs
        if not protein_str or not carbs_str or not fat_str:
            messagebox.showwarning(
                "Missing Input",
                "Please enter values for all fields:\n• Protein (g)\n• Carbohydrates (g)\n• Fats (g)"
            )
            return
        
        try:
            # Convert inputs to floats
            protein = float(protein_str)
            carbs = float(carbs_str)
            fat = float(fat_str)
            
            # Validate that inputs are non-negative
            if protein < 0 or carbs < 0 or fat < 0:
                messagebox.showwarning(
                    "Invalid Input",
                    "Please enter positive values only.\n\nNegative values are not allowed for nutritional content."
                )
                return
            
            # Validate that at least one value is non-zero
            if protein == 0 and carbs == 0 and fat == 0:
                messagebox.showwarning(
                    "Invalid Input",
                    "Please enter at least one non-zero nutritional value."
                )
                return
            
            # Create a dataframe with the input values in the correct order
            # The feature columns should match what was used during training
            input_data = pd.DataFrame({
                'category': [0],  # Default category encoding
                'protein': [protein],
                'carbs': [carbs],
                'fat': [fat],
                'iron': [0],  # Default values for other features
                'vitamin_c': [0]
            })
            
            # Reorder columns to match the model's expected feature order
            input_data = input_data[self.feature_columns]
            
            # Make prediction using the trained model
            predicted_calories = self.model.predict(input_data)[0]
            
            # Validate prediction output
            if predicted_calories < 0:
                raise ValueError("Model returned invalid negative calorie prediction")
            
            # Display result in the UI
            self.result_display.configure(
                text=f"Predicted Calories: {predicted_calories:.2f} kcal",
                text_color="#00ff00"
            )
            
            # Log the prediction
            print(f"\n✓ Prediction made:")
            print(f"  Protein: {protein}g")
            print(f"  Carbohydrates: {carbs}g")
            print(f"  Fats: {fat}g")
            print(f"  Predicted calories: {predicted_calories:.2f} kcal\n")
            
        except ValueError as ve:
            messagebox.showerror(
                "Invalid Input",
                f"Error: Please enter valid numbers.\n\nDetails: {str(ve)}"
            )
            print(f"ValueError during prediction: {ve}")
            
        except Exception as e:
            messagebox.showerror(
                "Prediction Error",
                f"An error occurred during prediction:\n\n{str(e)}"
            )
            print(f"Prediction error: {e}")

def main():
    root = ctk.CTk()
    app = FoodNutritionPredictor(root)
    root.mainloop()

if __name__ == "__main__":
    main()
