vsm_app/
├── app.py                 # Main Streamlit application
├── ocr_engine.py          # OCR processing module
├── excel_export.py        # Excel export functionality
├── requirements.txt       # Dependencies
└── .streamlit/
    └── config.toml        # Streamlit theme configuration
# .streamlit/config.toml
[theme]
primaryColor = "#8B4513"
backgroundColor = "#2C1810"
secondaryBackgroundColor = "#3D2317"
textColor = "#F5E6D3"
font = "sans serif"

[server]
maxUploadSize = 50
# ocr_engine.py
"""
VSM App - OCR Engine for Passbook Scanning
High-accuracy text extraction and structured parsing
"""

import easyocr
import cv2
import numpy as np
from PIL import Image
import re
from datetime import datetime
from typing import Optional
import io


class PassbookOCR:
    def __init__(self):
        # Initialize EasyOCR with English and Hindi support
        self.reader = easyocr.Reader(['en', 'hi'], gpu=True, verbose=False)
        
        # Regex patterns for extraction
        self.patterns = {
            'date': [
                r'\b(\d{2}[-/]\d{2}[-/]\d{4})\b',
                r'\b(\d{2}[-/]\d{2}[-/]\d{2})\b',
                r'\b(\d{4}[-/]\d{2}[-/]\d{2})\b',
                r'\b(\d{2}\s*[A-Za-z]{3}\s*\d{4})\b',
                r'\b(\d{2}\s*[A-Za-z]{3}\s*\d{2})\b',
            ],
            'cheque_upi': [
                r'\b(CHQ|CHEQUE|CHK)[\s.:-]*(\d{6,})\b',
                r'\b(\d{6,})\s*/\s*CHQ\b',
                r'\b(UPI)[\s/-]*([A-Za-z0-9@.-]+)\b',
                r'\b([A-Za-z0-9]+@[a-z]+)\b',  # UPI ID pattern
                r'\b(NEFT|RTGS|IMPS)[\s/-]*([A-Z0-9]+)\b',
            ],
            'amount': [
                r'\b(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\b',
                r'\b(Rs\.?\s*\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\b',
                r'\b(INR\s*\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\b',
            ],
            'flat_name': [
                r'\b(FLAT[\s./-]*[A-Z]?\d{1,4}[A-Z]?)\b',
                r'\b([A-Z]\s*[-/]?\s*\d{1,4})\b',
                r'\b(TOWER\s*[A-Z]?\s*[-/]?\s*\d{1,4})\b',
            ],
        }
        
        # Bank keywords for identification
        self.bank_keywords = [
            'SBI', 'STATE BANK', 'HDFC', 'ICICI', 'AXIS', 'KOTAK', 'PNB',
            'PUNJAB NATIONAL', 'BOB', 'BANK OF BARODA', 'CANARA', 'UNION BANK',
            'IDBI', 'YES BANK', 'INDUSIND', 'FEDERAL', 'BANDHAN', 'RBL',
            'IDFC', 'AU SMALL', 'EQUITAS', 'UJJIVAN', 'PAYTM', 'FINO'
        ]

    def preprocess_image(self, image: Image.Image) -> np.ndarray:
        """Enhanced image preprocessing for better OCR accuracy"""
        # Convert PIL to OpenCV format
        img_array = np.array(image)
        
        # Convert to grayscale if needed
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array
        
        # Resize if too small (improves OCR on low-res images)
        height, width = gray.shape
        if width < 1500:
            scale = 1500 / width
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        
        # Denoise
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        # Adaptive thresholding for varied lighting
        binary = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Morphological operations to clean up
        kernel = np.ones((1, 1), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # Deskew if needed
        cleaned = self._deskew(cleaned)
        
        return cleaned

    def _deskew(self, image: np.ndarray) -> np.ndarray:
        """Correct image skew"""
        coords = np.column_stack(np.where(image < 255))
        if len(coords) < 100:
            return image
            
        angle = cv2.minAreaRect(coords)[-1]
        
        if angle < -45:
            angle = 90 + angle
        elif angle > 45:
            angle = angle - 90
            
        if abs(angle) > 0.5:
            (h, w) = image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            image = cv2.warpAffine(
                image, M, (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE
            )
        
        return image

    def extract_text(self, image: Image.Image) -> list[dict]:
        """Extract text with bounding boxes and confidence scores"""
        processed = self.preprocess_image(image)
        
        # Run OCR with detailed output
        results = self.reader.readtext(
            processed,
            detail=1,
            paragraph=False,
            min_size=10,
            contrast_ths=0.1,
            adjust_contrast=0.8,
        )
        
        extracted = []
        for bbox, text, confidence in results:
            if confidence > 0.3:  # Filter low confidence
                extracted.append({
                    'text': text.strip(),
                    'confidence': confidence,
                    'bbox': bbox,
                    'y_center': (bbox[0][1] + bbox[2][1]) / 2
                })
        
        # Sort by vertical position (top to bottom)
        extracted.sort(key=lambda x: x['y_center'])
        
        return extracted

    def parse_transactions(self, ocr_results: list[dict]) -> list[dict]:
        """Parse OCR results into structured transaction data"""
        transactions = []
        
        # Group text by rows (similar y-coordinate)
        rows = self._group_into_rows(ocr_results)
        
        for row in rows:
            transaction = self._parse_row(row)
            if transaction and self._is_valid_transaction(transaction):
                transactions.append(transaction)
        
        return transactions

    def _group_into_rows(self, ocr_results: list[dict], threshold: int = 20) -> list[list[dict]]:
        """Group OCR results into rows based on y-coordinate"""
        if not ocr_results:
            return []
        
        rows = []
        current_row = [ocr_results[0]]
        current_y = ocr_results[0]['y_center']
        
        for item in ocr_results[1:]:
            if abs(item['y_center'] - current_y) < threshold:
                current_row.append(item)
            else:
                # Sort row by x-coordinate (left to right)
                current_row.sort(key=lambda x: x['bbox'][0][0])
                rows.append(current_row)
                current_row = [item]
                current_y = item['y_center']
        
        if current_row:
            current_row.sort(key=lambda x: x['bbox'][0][0])
            rows.append(current_row)
        
        return rows

    def _parse_row(self, row: list[dict]) -> Optional[dict]:
        """Parse a single row into transaction fields"""
        row_text = ' '.join([item['text'] for item in row])
        
        transaction = {
            'date': self._extract_date(row_text),
            'cheque_upi': self._extract_cheque_upi(row_text),
            'bank_name': self._extract_bank(row_text),
            'amount': self._extract_amount(row),
            'flat_name': self._extract_flat_name(row_text),
            'narration': self._extract_narration(row_text),
            'raw_text': row_text,
            'confidence': sum(item['confidence'] for item in row) / len(row)
        }
        
        return transaction

    def _extract_date(self, text: str) -> str:
        """Extract and normalize date"""
        for pattern in self.patterns['date']:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                date_str = match.group(1)
                return self._normalize_date(date_str)
        return ''

    def _normalize_date(self, date_str: str) -> str:
        """Convert various date formats to DD-MM-YYYY"""
        formats = [
            '%d-%m-%Y', '%d/%m/%Y', '%d-%m-%y', '%d/%m/%y',
            '%Y-%m-%d', '%Y/%m/%d', '%d %b %Y', '%d %b %y',
            '%d%b%Y', '%d%b%y'
        ]
        
        date_str = date_str.strip()
        
        for fmt in formats:
            try:
                dt = datetime.strptime(date_str, fmt)
                return dt.strftime('%d-%m-%Y')
            except ValueError:
                continue
        
        return date_str

    def _extract_cheque_upi(self, text: str) -> str:
        """Extract cheque number or UPI reference"""
        for pattern in self.patterns['cheque_upi']:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                groups = match.groups()
                if len(groups) >= 2:
                    return f"{groups[0]}/{groups[1]}"
                return groups[0]
        return ''

    def _extract_bank(self, text: str) -> str:
        """Identify bank name from text"""
        text_upper = text.upper()
        for bank in self.bank_keywords:
            if bank in text_upper:
                return bank
        return ''

    def _extract_amount(self, row: list[dict]) -> str:
        """Extract amount - typically the rightmost number"""
        amounts = []
        
        for item in row:
            text = item['text'].replace(',', '').replace(' ', '')
            # Look for number patterns
            matches = re.findall(r'[\d]+\.?\d*', text)
            for m in matches:
                try:
                    val = float(m)
                    if val > 0:
                        amounts.append({
                            'value': val,
                            'text': m,
                            'x_pos': item['bbox'][0][0]
                        })
                except ValueError:
                    continue
        
        if not amounts:
            return ''
        
        # Return the rightmost reasonable amount
        amounts.sort(key=lambda x: x['x_pos'], reverse=True)
        for amt in amounts:
            if 1 <= amt['value'] <= 99999999:  # Reasonable range
                return f"{amt['value']:,.2f}"
        
        return ''

    def _extract_flat_name(self, text: str) -> str:
        """Extract flat number or member name"""
        for pattern in self.patterns['flat_name']:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).upper()
        
        # Try to extract name (capitalized words)
        words = text.split()
        names = [w for w in words if w.isalpha() and w[0].isupper() and len(w) > 2]
        if names:
            return ' '.join(names[:3])  # Max 3 words
        
        return ''

    def _extract_narration(self, text: str) -> str:
        """Extract transaction narration/description"""
        # Remove already extracted components
        narration = text
        
        # Remove dates
        for pattern in self.patterns['date']:
            narration = re.sub(pattern, '', narration)
        
        # Remove amounts
        narration = re.sub(r'\b\d{1,3}(?:,\d{3})*(?:\.\d{2})?\b', '', narration)
        
        # Clean up
        narration = re.sub(r'\s+', ' ', narration).strip()
        
        # Limit length
        if len(narration) > 100:
            narration = narration[:100] + '...'
        
        return narration

    def _is_valid_transaction(self, transaction: dict) -> bool:
        """Check if transaction has minimum required fields"""
        has_date = bool(transaction.get('date'))
        has_amount = bool(transaction.get('amount'))
        
        # Must have at least date or amount
        return has_date or has_amount


def process_passbook_image(image_file) -> tuple[list[dict], str]:
    """
    Main function to process passbook image
    Returns: (transactions list, status message)
    """
    try:
        # Load image
        image = Image.open(image_file)
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Initialize OCR
        ocr = PassbookOCR()
        
        # Extract text
        ocr_results = ocr.extract_text(image)
        
        if not ocr_results:
            return [], "No text detected in image. Please ensure the image is clear and well-lit."
        
        # Parse into transactions
        transactions = ocr.parse_transactions(ocr_results)
        
        if not transactions:
            return [], "Could not identify transaction rows. Try a clearer image."
        
        return transactions, f"Successfully extracted {len(transactions)} transactions"
        
    except Exception as e:
        return [], f"Error processing image: {str(e)}"
# excel_export.py
"""
VSM App - Excel Export Module
Converts transaction data to formatted Excel files
"""

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import (
    Font, Alignment, Border, Side, PatternFill, NamedStyle
)
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.utils import get_column_letter
import io
from datetime import datetime


class ExcelExporter:
    def __init__(self):
        self.columns = [
            ('date', 'Date', 15),
            ('cheque_upi', 'Cheque No./UPI', 25),
            ('bank_name', 'Bank Name', 20),
            ('amount', 'Amount (₹)', 18),
            ('flat_name', 'Flat No./Name', 20),
            ('narration', 'Narration', 40),
        ]
        
        # Define styles
        self.header_fill = PatternFill(
            start_color='8B4513',
            end_color='8B4513',
            fill_type='solid'
        )
        self.header_font = Font(
            bold=True,
            color='FFFFFF',
            size=11
        )
        self.data_font = Font(size=10)
        self.border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        self.alt_fill = PatternFill(
            start_color='F5E6D3',
            end_color='F5E6D3',
            fill_type='solid'
        )

    def create_excel(self, transactions: list[dict], filename: str = None) -> io.BytesIO:
        """Create formatted Excel file from transactions"""
        wb = Workbook()
        ws = wb.active
        ws.title = "Passbook Transactions"
        
        # Add title row
        ws.merge_cells('A1:F1')
        title_cell = ws['A1']
        title_cell.value = "VSM Passbook Transactions"
        title_cell.font = Font(bold=True, size=16, color='8B4513')
        title_cell.alignment = Alignment(horizontal='center', vertical='center')
        ws.row_dimensions[1].height = 30
        
        # Add metadata row
        ws.merge_cells('A2:F2')
        meta_cell = ws['A2']
        meta_cell.value = f"Generated on: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')} | Total Entries: {len(transactions)}"
        meta_cell.font = Font(italic=True, size=9, color='666666')
        meta_cell.alignment = Alignment(horizontal='center')
        ws.row_dimensions[2].height = 20
        
        # Add empty row
        ws.row_dimensions[3].height = 10
        
        # Add headers (row 4)
        header_row = 4
        for col_idx, (key, title, width) in enumerate(self.columns, 1):
            cell = ws.cell(row=header_row, column=col_idx, value=title)
            cell.fill = self.header_fill
            cell.font = self.header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = self.border
            ws.column_dimensions[get_column_letter(col_idx)].width = width
        
        ws.row_dimensions[header_row].height = 25
        
        # Add data rows
        for row_idx, transaction in enumerate(transactions, header_row + 1):
            for col_idx, (key, _, _) in enumerate(self.columns, 1):
                value = transaction.get(key, '')
                cell = ws.cell(row=row_idx, column=col_idx, value=value)
                cell.font = self.data_font
                cell.border = self.border
                
                # Alignment based on column
                if key == 'amount':
                    cell.alignment = Alignment(horizontal='right')
                elif key == 'date':
                    cell.alignment = Alignment(horizontal='center')
                else:
                    cell.alignment = Alignment(horizontal='left')
                
                # Alternating row colors
                if row_idx % 2 == 0:
                    cell.fill = self.alt_fill
            
            ws.row_dimensions[row_idx].height = 22
        
        # Add summary section
        summary_row = header_row + len(transactions) + 2
        ws.merge_cells(f'A{summary_row}:C{summary_row}')
        summary_cell = ws[f'A{summary_row}']
        summary_cell.value = "Total Amount:"
        summary_cell.font = Font(bold=True, size=11)
        summary_cell.alignment = Alignment(horizontal='right')
        
        # Calculate total
        total = sum(
            float(t.get('amount', '0').replace(',', ''))
            for t in transactions
            if t.get('amount')
        )
        
        total_cell = ws[f'D{summary_row}']
        total_cell.value = f"₹ {total:,.2f}"
        total_cell.font = Font(bold=True, size=11, color='8B4513')
        total_cell.alignment = Alignment(horizontal='right')
        
        # Freeze panes
        ws.freeze_panes = 'A5'
        
        # Save to BytesIO
        output = io.BytesIO()
        wb.save(output)
        output.seek(0)
        
        return output

    def create_dataframe(self, transactions: list[dict]) -> pd.DataFrame:
        """Create pandas DataFrame from transactions"""
        df = pd.DataFrame(transactions)
        
        # Ensure all columns exist
        for key, title, _ in self.columns:
            if key not in df.columns:
                df[key] = ''
        
        # Select and rename columns
        column_mapping = {key: title for key, title, _ in self.columns}
        df = df[[key for key, _, _ in self.columns]]
        df = df.rename(columns=column_mapping)
        
        return df


def export_to_excel(transactions: list[dict]) -> io.BytesIO:
    """Quick export function"""
    exporter = ExcelExporter()
    return exporter.create_excel(transactions)
# app.py
"""
VSM App - Passbook Scanner Application
Main Streamlit interface with brown aesthetic theme
"""

import streamlit as st
from PIL import Image
import pandas as pd
from datetime import datetime
import io

# Import local modules
from ocr_engine import process_passbook_image, PassbookOCR
from excel_export import ExcelExporter, export_to_excel

# Page configuration
st.set_page_config(
    page_title="VSM Passbook Scanner",
    page_icon="📒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for brown aesthetic
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #2C1810 0%, #3D2317 50%, #4A2C1A 100%);
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1A0F0A 0%, #2C1810 100%);
        border-right: 2px solid #8B4513;
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: #F5E6D3;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #D4A574 !important;
        font-family: 'Georgia', serif;
    }
    
    /* Cards/Containers */
    .stContainer, [data-testid="stVerticalBlock"] > div {
        background-color: rgba(61, 35, 23, 0.5);
        border-radius: 10px;
        padding: 10px;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #8B4513 0%, #A0522D 100%);
        color: #F5E6D3;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #A0522D 0%, #CD853F 100%);
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(139, 69, 19, 0.4);
    }
    
    /* File uploader */
    [data-testid="stFileUploader"] {
        background-color: rgba(61, 35, 23, 0.7);
        border: 2px dashed #8B4513;
        border-radius: 10px;
        padding: 20px;
    }
    
    /* Data editor/table */
    [data-testid="stDataFrame"] {
        background-color: #3D2317;
        border-radius: 10px;
    }
    
    /* Metrics */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #3D2317 0%, #4A2C1A 100%);
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #8B4513;
    }
    
    /* Success/Info messages */
    .stSuccess {
        background-color: rgba(76, 175, 80, 0.2);
        border-left: 4px solid #4CAF50;
    }
    
    .stInfo {
        background-color: rgba(139, 69, 19, 0.2);
        border-left: 4px solid #8B4513;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: #3D2317;
        border-radius: 8px;
        color: #D4A574;
    }
    
    /* Logo styling */
    .logo-container {
        text-align: center;
        padding: 20px 0;
        border-bottom: 2px solid #8B4513;
        margin-bottom: 20px;
    }
    
    .logo-text {
        font-size: 2.5rem;
        font-weight: bold;
        color: #D4A574;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
        font-family: 'Georgia', serif;
    }
    
    .logo-subtitle {
        color: #A0522D;
        font-size: 0.9rem;
        margin-top: 5px;
    }
    
    /* Sidebar menu items */
    .sidebar-menu-item {
        padding: 12px 15px;
        margin: 5px 0;
        border-radius: 8px;
        cursor: pointer;
        transition: all 0.3s ease;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .sidebar-menu-item:hover {
        background-color: rgba(139, 69, 19, 0.3);
    }
    
    .sidebar-menu-item.active {
        background: linear-gradient(135deg, #8B4513 0%, #A0522D 100%);
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables"""
    if 'transactions' not in st.session_state:
        st.session_state.transactions = []
    if 'processed_image' not in st.session_state:
        st.session_state.processed_image = None
    if 'current_page' not in st.session_state:
        st.session_state.current_page = 'scanner'
    if 'history' not in st.session_state:
        st.session_state.history = []


def render_sidebar():
    """Render sidebar with navigation and options"""
    with st.sidebar:
        # Logo
        st.markdown("""
        <div class="logo-container">
            <div class="logo-text">📒 VSM</div>
            <div class="logo-subtitle">Passbook Scanner</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Navigation
        st.markdown("### 📌 Navigation")
        
        pages = {
            'scanner': ('🔍', 'Scan Passbook'),
            'transactions': ('📊', 'View Transactions'),
            'export': ('📥', 'Export Data'),
            'history': ('📜', 'Scan History'),
            'settings': ('⚙️', 'Settings'),
            'help': ('❓', 'Help & Guide'),
        }
        
        for key, (icon, label) in pages.items():
            if st.button(f"{icon} {label}", key=f"nav_{key}", use_container_width=True):
                st.session_state.current_page = key
                st.rerun()
        
        st.markdown("---")
        
        # Quick stats
        st.markdown("### 📈 Quick Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Scanned", len(st.session_state.history))
        with col2:
            total_txns = sum(len(h.get('transactions', [])) for h in st.session_state.history)
            st.metric("Entries", total_txns)
        
        st.markdown("---")
        
        # App info
        st.markdown("""
        <div style="text-align: center; padding: 10px; color: #8B7355; font-size: 0.8rem;">
            <p>VSM App v1.0.0</p>
            <p>© 2026 VSM Technologies</p>
        </div>
        """, unsafe_allow_html=True)


def render_scanner_page():
    """Main scanner page"""
    st.markdown("## 🔍 Scan Passbook")
    st.markdown("Upload your passbook image for instant OCR extraction")
    
    # Upload section
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Drop your passbook image here",
            type=['png', 'jpg', 'jpeg', 'tiff', 'bmp'],
            help="Supported formats: PNG, JPG, JPEG, TIFF, BMP"
        )
        
        if uploaded_file:
            # Preview
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
            # Process button
            if st.button("🚀 Process Image", type="primary", use_container_width=True):
                with st.spinner("Analyzing passbook... Please wait"):
                    # Reset file pointer
                    uploaded_file.seek(0)
                    
                    # Process
                    transactions, message = process_passbook_image(uploaded_file)
                    
                    if transactions:
                        st.session_state.transactions = transactions
                        st.session_state.processed_image = uploaded_file.name
                        
                        # Add to history
                        st.session_state.history.append({
                            'filename': uploaded_file.name,
                            'timestamp': datetime.now().isoformat(),
                            'transactions': transactions,
                            'count': len(transactions)
                        })
                        
                        st.success(f"✅ {message}")
                        st.balloons()
                    else:
                        st.error(f"❌ {message}")
    
    with col2:
        st.markdown("### 📋 Tips for Best Results")
        st.info("""
        1. **Good lighting** - Avoid shadows
        2. **Flat surface** - No wrinkles
        3. **Clear focus** - Sharp text
        4. **Full page** - Include all columns
        5. **High resolution** - Min 1000px width
        """)
        
        st.markdown("### 🎯 Supported Banks")
        st.markdown("""
        - SBI / State Bank
        - HDFC Bank
        - ICICI Bank
        - Axis Bank
        - Kotak Mahindra
        - And 20+ more...
        """)


def render_transactions_page():
    """View and edit transactions"""
    st.markdown("## 📊 Transaction Data")
    
    if not st.session_state.transactions:
        st.warning("No transactions scanned yet. Go to Scanner to upload a passbook image.")
        return
    
    # Summary metrics
    transactions = st.session_state.transactions
    col1, col2, col3, col4 = st.columns(4)
    
    total_amount = sum(
        float(t.get('amount', '0').replace(',', ''))
        for t in transactions if t.get('amount')
    )
    
    with col1:
        st.metric("Total Entries", len(transactions))
    with col2:
        st.metric("Total Amount", f"₹{total_amount:,.2f}")
    with col3:
        with_date = sum(1 for t in transactions if t.get('date'))
        st.metric("With Date", with_date)
    with col4:
        avg_confidence = sum(t.get('confidence', 0) for t in transactions) / len(transactions)
        st.metric("Avg Confidence", f"{avg_confidence:.1%}")
    
    st.markdown("---")
    
    # Editable data table
    st.markdown("### ✏️ Edit Transactions")
    st.caption("Double-click any cell to edit. Changes are saved automatically.")
    
    # Create DataFrame
    df = pd.DataFrame(transactions)
    display_columns = ['date', 'cheque_upi', 'bank_name', 'amount', 'flat_name', 'narration']
    
    # Ensure all columns exist
    for col in display_columns:
        if col not in df.columns:
            df[col] = ''
    
    df = df[display_columns]
    
    # Column configuration
    column_config = {
        'date': st.column_config.TextColumn('Date', width='medium'),
        'cheque_upi': st.column_config.TextColumn('Cheque/UPI', width='large'),
        'bank_name': st.column_config.TextColumn('Bank', width='medium'),
        'amount': st.column_config.TextColumn('Amount (₹)', width='medium'),
        'flat_name': st.column_config.TextColumn('Flat/Name', width='medium'),
        'narration': st.column_config.TextColumn('Narration', width='large'),
    }
    
    edited_df = st.data_editor(
        df,
        column_config=column_config,
        use_container_width=True,
        num_rows="dynamic",
        hide_index=True
    )
    
    # Update session state with edits
    st.session_state.transactions = edited_df.to_dict('records')
    
    # Add new row button
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("➕ Add Row"):
            new_row = {col: '' for col in display_columns}
            st.session_state.transactions.append(new_row)
            st.rerun()


def render_export_page():
    """Export data page"""
    st.markdown("## 📥 Export Data")
    
    if not st.session_state.transactions:
        st.warning("No data to export. Scan a passbook first.")
        return
    
    transactions = st.session_state.transactions
    
    st.markdown("### Export Options")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📗 Excel Export")
        st.markdown("Formatted spreadsheet with styling")
        
        # Generate Excel
        excel_buffer = export_to_excel(transactions)
        
        filename = f"vsm_passbook_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        
        st.download_button(
            label="⬇️ Download Excel",
            data=excel_buffer,
            file_name=filename,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )
    
    with col2:
        st.markdown("#### 📄 CSV Export")
        st.markdown("Simple comma-separated format")
        
        # Generate CSV
        df = pd.DataFrame(transactions)
        csv_buffer = df.to_csv(index=False)
        
        csv_filename = f"vsm_passbook_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        st.download_button(
            label="⬇️ Download CSV",
            data=csv_buffer,
            file_name=csv_filename,
            mime="text/csv",
            use_container_width=True
        )
    
    st.markdown("---")
    
    # Preview
    st.markdown("### 👀 Export Preview")
    exporter = ExcelExporter()
    preview_df = exporter.create_dataframe(transactions)
    st.dataframe(preview_df, use_container_width=True, hide_index=True)


def render_history_page():
    """Scan history page"""
    st.markdown("## 📜 Scan History")
    
    if not st.session_state.history:
        st.info("No scans yet. Your scan history will appear here.")
        return
    
    for idx, scan in enumerate(reversed(st.session_state.history)):
        with st.expander(f"📄 {scan['filename']} - {scan['timestamp'][:10]}"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Entries", scan['count'])
            with col2:
                st.metric("Timestamp", scan['timestamp'][11:19])
            with col3:
                if st.button("Load", key=f"load_{idx}"):
                    st.session_state.transactions = scan['transactions']
                    st.session_state.current_page = 'transactions'
                    st.rerun()
    
    # Clear history button
    if st.button("🗑️ Clear History", type="secondary"):
        st.session_state.history = []
        st.rerun()


def render_settings_page():
    """Settings page"""
    st.markdown("## ⚙️ Settings")
    
    st.markdown("### OCR Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.selectbox(
            "Primary Language",
            ["English", "Hindi", "English + Hindi"],
            index=2
        )
        
        st.slider(
            "Confidence Threshold",
            min_value=0.1,
            max_value=0.9,
            value=0.3,
            step=0.1,
            help="Minimum confidence for text detection"
        )
    
    with col2:
        st.checkbox("Enable GPU Acceleration", value=True)
        st.checkbox("Auto-enhance Images", value=True)
        st.checkbox("Detect Table Structure", value=True)
    
    st.markdown("---")
    
    st.markdown("### Export Settings")
    
    st.selectbox(
        "Default Export Format",
        ["Excel (.xlsx)", "CSV (.csv)", "Both"]
    )
    
    st.text_input(
        "Default Filename Prefix",
        value="vsm_passbook"
    )


def render_help_page():
    """Help and guide page"""
    st.markdown("## ❓ Help & Guide")
    
    st.markdown("""
    ### 🚀 Getting Started
    
    1. **Upload** - Go to Scanner and upload your passbook image
    2. **Review** - Check extracted data in Transactions
    3. **Edit** - Double-click cells to correct any errors
    4. **Export** - Download your data as Excel or CSV
    
    ---
    
    ### 📝 Column Descriptions
    
    | Column | Description |
    |--------|-------------|
    | **Date** | Transaction date (DD-MM-YYYY) |
    | **Cheque/UPI** | Cheque number or UPI reference |
    | **Bank** | Identified bank name |
    | **Amount** | Transaction amount in ₹ |
    | **Flat/Name** | Flat number or member name |
    | **Narration** | Transaction description |
    
    ---
    
    ### 🔧 Troubleshooting
    
    **Low accuracy?**
    - Use higher resolution images
    - Ensure good lighting
    - Keep passbook flat while photographing
    
    **Missing data?**
    - You can manually add rows in Transactions
    - Edit cells by double-clicking
    
    ---
    
    ### 📞 Support
    
    Contact: support@vsm-app.com
    """)


def main():
    """Main application entry point"""
    init_session_state()
    render_sidebar()
    
    # Route to current page
    page = st.session_state.current_page
    
    if page == 'scanner':
        render_scanner_page()
    elif page == 'transactions':
        render_transactions_page()
    elif page == 'export':
        render_export_page()
    elif page == 'history':
        render_history_page()
    elif page == 'settings':
        render_settings_page()
    elif page == 'help':
        render_help_page()


if __name__ == "__main__":
    main()
# Create project directory
mkdir vsm_app && cd vsm_app

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Create .streamlit folder and config
mkdir .streamlit

# Run the app
streamlit run app.py