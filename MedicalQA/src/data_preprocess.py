import os
import json
import openpyxl
from PIL import Image
import pandas as pd
import pdfplumber
import pytesseract

def extract_text_from_pdf(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        text = ""
        for page in pdf.pages:
            text += page.extract_text()
        return text

def extract_text_from_image(image_path):
    image = Image.open(image_path)
    # 使用简体中文和英文语言包进行识别
    text = pytesseract.image_to_string(image, lang='chi_sim+eng')
    return text

def extract_text_from_excel(excel_path):
    df = pd.read_excel(excel_path)
    text = df.to_string()
    return text

def preprocess_data(xlsx_path):
    """处理数据的主要函数"""
    # 数据表相对路径
    relative_path = 'dataset/medical-QA/COADQA.xlsx'

    # 获取完整路径
    file_path = os.path.join(os.getcwd(), relative_path)

    if os.path.exists(file_path):
        workbook = openpyxl.load_workbook(file_path)

        all_qa_data = []

        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]

            qa_data = []

            for row in sheet.iter_rows(min_row=1, values_only=True):
                question = row[0]
                answer = ''
                if len(row) == 3:
                    if row[1]:
                        answer = row[1]
                    if row[2]:
                        answer += "\n" + row[2]
                elif len(row) == 2:
                    if row[1] and isinstance(row[1], str):
                        answer = row[1]
                    else:
                        continue
                        image = row[1]
                        image_path = 'temp_image.png'
                        if hasattr(sheet, '_drawings'):
                            images = sheet._drawings
                            if images:
                                image_ref = images[0]._data()
                                with open(image_path, 'wb') as img_file:
                                    img_file.write(image_ref)
                        else:
                            print("No images found in the sheet.")

                        # 使用 TesseractOCR 识别图片
                        result = extract_text_from_image(image_path)
                        if result:
                            answer += result
                        os.remove(image_path)
                else:
                    continue
                qa_data.append({'question': question, 'answer': answer})
            all_qa_data.extend(qa_data)
        # 将所有Q&A数据转换成JSON格式
        json_data = json.dumps(all_qa_data, ensure_ascii=False, indent=4)

        # 写成JSON文件
        with open('dataset/medical-QA/qa_database.json', 'w', encoding='utf-8') as json_file:
            json_file.write(json_data)
    else:
        print("文件不存在")