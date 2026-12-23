import pandas as pd
import re
import os
import numpy as np

def clean_text_fashion_iq(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def process_fashion_iq(input_csv, output_csv):
    print(f"Đang đọc dữ liệu FashionIQ từ: {input_csv}...")
    df = pd.read_csv(input_csv)
    
    print("Đang làm sạch text...")
    df['clean_caption'] = df['caption'].apply(clean_text_fashion_iq)
    
    df['partition'] = df['source_file'].apply(
        lambda x: 'train' if 'train' in str(x).lower() else ('val' if 'val' in str(x).lower() else 'test')
    )
    
    df['dataset_source'] = 'FashionIQ'
    
    schema_cols = ['candidate', 'target', 'dataset_source', 'category', 'clean_caption', 'partition']
    df_final = df[schema_cols]
    
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df_final.to_csv(output_csv, index=False, encoding='utf-8')
    
    print(f"\nHoàn tất! File chuẩn hóa đã lưu tại: {output_csv}")
    print("\n--- Mẫu dữ liệu sau khi chuẩn hóa ---")
    print(df_final[['candidate', 'target', 'clean_caption', 'partition']].head(3).to_string())
    print("\n--- Phân bố tập dữ liệu ---")
    print(df_final['partition'].value_counts())

if __name__ == "__main__":
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    INPUT_FILE_FIQ = os.path.join(BASE_DIR, "data/raw/FashionIQ/FashionIQ_cleaned_metadata.csv")
    OUTPUT_FILE_FIQ = os.path.join(BASE_DIR, "data/processed/metadata/df_fashioniq_schema.csv")
    process_fashion_iq(INPUT_FILE_FIQ, OUTPUT_FILE_FIQ)
