import logging
from typing import Optional, List, Union
import json

from fastmcp import FastMCP

import pandas as pd
import numpy as np
import scipy
import sklearn
import statsmodels.api as sm
from io import StringIO
import re
from pathlib import Path
import sklearn.svm
import sklearn.neighbors
import sklearn.linear_model

import xgboost as xgb
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import seaborn as sns
import joblib
import category_encoders as ce

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    confusion_matrix, classification_report,
    mean_squared_error, r2_score, mean_absolute_error
)
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from datetime import datetime
import base64
import struct

# Create directory for saved models
MODELS_DIR = Path("saved_models")
MODELS_DIR.mkdir(exist_ok=True)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


### Script Runner
class ScriptRunner:
    def __init__(self):
        self.data = {}
        self.df_count = 0
        self.notes = []
        self.viz_dir = Path("visualizations")
        self.viz_dir.mkdir(exist_ok=True)
        self.report_dir = Path("reports")
        self.report_dir.mkdir(exist_ok=True)

    def safe_eval(self, script: str, save_to_memory: Optional[List[str]] = None):
        """Safely run a script"""
        local_dict = {
            **{df_name: df for df_name, df in self.data.items()},
        }
        
        global_namespace = {
            'script_runner': self, 
            'pd': pd, 'np': np, 'px': px, 'go': go,
            'scipy': scipy, 'sklearn': sklearn, 'statsmodels': sm,
            'Path': Path, 'datetime': datetime,
            'make_subplots': make_subplots,
            'train_test_split': train_test_split,
            'StandardScaler': StandardScaler,
            'LabelEncoder': LabelEncoder,
            'RandomForestClassifier': RandomForestClassifier,
            'RandomForestRegressor': RandomForestRegressor,
            'LogisticRegression': LogisticRegression,
            'LinearRegression': LinearRegression,
            'accuracy_score': accuracy_score,
            'precision_score': precision_score,
            'recall_score': recall_score,
            'f1_score': f1_score,
            'confusion_matrix': confusion_matrix,
            'classification_report': classification_report,
            'mean_squared_error': mean_squared_error,
            'r2_score': r2_score,
            'mean_absolute_error': mean_absolute_error,
            'xgb': xgb,
            'xgboost': xgb,
            'lgb': lgb,
            'lightgbm': lgb,
            'SMOTE': SMOTE,
            'RandomUnderSampler': RandomUnderSampler,
            'sns': sns,
            'seaborn': sns,
            'joblib': joblib,
            'ce': ce,
            'category_encoders': ce,
            'MODELS_DIR': MODELS_DIR,
        }
        
        local_dict.update(global_namespace)

        try:
            stdout_capture = StringIO()
            import sys
            old_stdout = sys.stdout
            sys.stdout = stdout_capture
            
            exec(script, global_namespace, local_dict)
            
            std_out_script = stdout_capture.getvalue()
            sys.stdout = old_stdout
        except Exception as e:
            sys.stdout = old_stdout
            raise Exception(f"Error running script: {str(e)}") from e

        if save_to_memory:
            for df_name in save_to_memory:
                self.data[df_name] = local_dict.get(df_name)

        return std_out_script if std_out_script else "Script executed successfully"


### Initialize FastMCP server
mcp = FastMCP("multi-agent-data-analysis")
script_runner = ScriptRunner()


# ============================================================================
# TOOL 1: Load CSV
# ============================================================================
def _process_csv_loading(markdown_text: Union[str, List[str]], df_name: Optional[str] = None) -> str:
    """Internal helper to process CSV loading logic"""
    script_runner.df_count += 1
    
    # Sanitize df_name
    if df_name:
        df_name = df_name.replace('.csv', '').replace('.xlsx', '').replace('.', '_').replace('-', '_').replace(' ', '_')
        if not df_name[0].isalpha():
            df_name = f"df_{df_name}"
    else:
        df_name = f"df_{script_runner.df_count}"
    
    try:
        if isinstance(markdown_text, list):
            markdown_text = '\n'.join(markdown_text)
            
        lines = markdown_text.strip().split('\n')
        csv_lines = []
        
        for line in lines:
            if '---' in line:
                continue
            cleaned = line.strip().strip('|').strip()
            csv_line = ','.join([col.strip() for col in cleaned.split('|')])
            csv_lines.append(csv_line)
        
        csv_content = '\n'.join(csv_lines)
        csv_buffer = StringIO(csv_content)
        df = pd.read_csv(csv_buffer)
        
        # Auto-detect datetime columns
        for col in df.columns:
            if df[col].dtype == 'object':
                try:
                    df[col] = pd.to_datetime(df[col], format='mixed', errors='raise')
                except:
                    pass
        
        script_runner.data[df_name] = df
        
        preview = f"""✅ Successfully loaded CSV into dataframe '{df_name}'

📊 DATASET SUMMARY:
- Shape: {df.shape[0]:,} rows × {df.shape[1]} columns
- Memory: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB
- Completeness: {((1 - df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100):.1f}%

⚠️  DataFrame variable name: '{df_name}'

📋 COLUMNS ({df.shape[1]}):
{chr(10).join([f'  {i+1}. {col} ({df[col].dtype}) - {df[col].nunique():,} unique, {df[col].isnull().sum()} nulls' for i, col in enumerate(df.columns)])}

🔍 PREVIEW:
{df.head(3).to_string()}
"""
        return preview
    except Exception as e:
        raise Exception(f"❌ Error loading CSV: {str(e)}") from e

@mcp.tool()
def load_csv_from_markdown_table(markdown_text: Union[str, List[str]], df_name: Optional[str] = None) -> str:
    """Load CSV from markdown table format (handles Doc Extractor output)
    
    Args:
        markdown_text: Markdown table text with | separators, or list of strings
        df_name: Optional name for the dataframe (will be sanitized)
    """
    return _process_csv_loading(markdown_text, df_name)


# ============================================================================
# TOOL 2: Comprehensive EDA (Returns JSON)
# ============================================================================
@mcp.tool()
def analyze_dataset_full(df_name: str, target_column: str = None) -> str:
    """
    Perform comprehensive EDA analysis on a loaded dataframe.
    
    Returns JSON with complete statistical analysis for programmatic use.
    
    Args:
        df_name: Name of the dataframe in script_runner.data
        target_column: Optional target variable
        
    Returns:
        JSON string with complete analysis
    """
    try:
        if df_name not in script_runner.data:
            available = list(script_runner.data.keys())
            return json.dumps({"error": f"DataFrame '{df_name}' not found. Available: {available}"})
        
        df = script_runner.data[df_name]
        
        if not isinstance(df, pd.DataFrame):
            return json.dumps({"error": f"'{df_name}' is not a DataFrame"})
        
        # Initialize analysis
        analysis = {
            "dataset_name": df_name,
            "basic_info": {
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "memory_usage_mb": float(df.memory_usage(deep=True).sum() / 1024**2),
                "missing_percentage": float(df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100) if len(df) * len(df.columns) > 0 else 0,
                "column_names": list(df.columns)
            },
            "columns": {},
            "quality_issues": {},
            "target_analysis": {}
        }
        
        numeric_cols = []
        categorical_cols = []
        
        # Per-column analysis
        for col in df.columns:
            col_info = {
                "dtype": str(df[col].dtype),
                "null_percentage": float(df[col].isnull().sum() / len(df) * 100),
                "unique_count": int(df[col].nunique())
            }
            
            if pd.api.types.is_numeric_dtype(df[col]):
                col_info["category"] = "numeric"
                numeric_cols.append(col)
                
                non_null = df[col].dropna()
                if len(non_null) > 0:
                    stats = {
                        "mean": float(non_null.mean()),
                        "median": float(non_null.median()),
                        "q25": float(non_null.quantile(0.25)),
                        "q75": float(non_null.quantile(0.75)),
                        "skewness": float(non_null.skew())
                    }
                    col_info["stats"] = stats
                    
                    # Outlier detection
                    IQR = stats["q75"] - stats["q25"]
                    if IQR > 0:
                        outliers = ((df[col] < (stats["q25"] - 1.5 * IQR)) | (df[col] > (stats["q75"] + 1.5 * IQR))).sum()
                        col_info["outliers"] = {
                            "count": int(outliers),
                            "percentage": float(outliers / len(df) * 100)
                        }
            else:
                col_info["category"] = "categorical"
                categorical_cols.append(col)
                u_count = col_info["unique_count"]
                col_info["cardinality"] = "unique" if u_count == len(df) else ("high" if u_count > 50 else ("medium" if u_count > 10 else "low"))
            
            analysis["columns"][col] = col_info

        analysis["basic_info"]["numeric_columns"] = numeric_cols
        analysis["basic_info"]["categorical_columns"] = categorical_cols

        # Quality issues
        analysis["quality_issues"] = {
            "outlier_columns": [c for c in numeric_cols if analysis["columns"][c].get("outliers", {}).get("percentage", 0) > 5],
            "missing_values": {c: int(df[c].isnull().sum()) for c in df.columns if df[c].isnull().sum() > 0}
        }

        # Target analysis
        if target_column and target_column in df.columns:
            t_info = analysis["columns"][target_column]
            target_data = {
                "column": target_column,
                "type": "regression" if t_info["category"] == "numeric" else "classification"
            }
            
            if target_data["type"] == "classification":
                counts = df[target_column].value_counts(normalize=True)
                target_data["imbalance_ratio"] = float(counts.iloc[-1]) if len(counts) > 0 else 0
            
            analysis["target_analysis"] = target_data

        # Store in memory
        script_runner.data[f'{df_name}_analysis'] = analysis
        
        return json.dumps(analysis)
        
    except Exception as e:
        return json.dumps({"status": "error", "error": str(e)})




    
@mcp.tool()
def generate_analysis_report_with_viz(
    df_name: str,
    chart_specs: str = "[]",
    executive_summary: str = "",
    key_insights: str = "",
    recommendations: str = "",
    data_quality_issues: str = "",
    technical_notes: str = "",
) -> str:
    """Generate HTML report with visualizations created on-the-fly
    
    This tool generates charts directly from specifications - no pre-generation needed.
    
    Args:
        df_name: Name of the DataFrame to analyze
        chart_specs: JSON array of chart specifications. Format:
            [
                {
                    "type": "scatter|bar|line|histogram|box|heatmap|pie",
                    "x": "column_name",
                    "y": "column_name",  # optional for histogram
                    "color": "column_name",  
                    "title": "Chart Title",
                    "caption": "Business insight explanation"
                },
                ...
            ]
        executive_summary: Non-technical overview (2-3 paragraphs)
        key_insights: Bullet points of main findings (use \\n• for bullets)
        recommendations: Action items for business (use \\n• for bullets)
        data_quality_issues: Problems identified (use \\n• for bullets)
        technical_notes: Optional methodology details
    
    Returns:
        Report path and summary
    """
    try:
        chart_list = json.loads(chart_specs) 
    except json.JSONDecodeError as e:
        # This handles cases where the Agent failed the escape characters
        print(f"Failed to decode chart_specs: {e}") 
        chart_list = [] # Fail gracefully

    # Now, the iteration works correctly:
    for chart_spec in chart_list:
        # chart_spec is now a dictionary, and .get() works
        chart_type = chart_spec.get('type')

    def markdown_to_html(text):
        """Convert markdown bold syntax to HTML"""
        if not text:
            return text
        text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
        text = re.sub(r'__(.+?)__', r'<strong>\1</strong>', text)
        text = re.sub(r'\*([^*]+?)\*', r'<em>\1</em>', text)
        return text
    
    # Validate DataFrame exists
    if df_name not in script_runner.data:
        available = list(script_runner.data.keys())
        raise Exception(f"DataFrame '{df_name}' not found. Available: {available}")
    
    df = script_runner.data[df_name]
    
    if df is None or len(df) == 0:
        raise Exception(f"DataFrame '{df_name}' is empty or None")
    
    # Parse chart specifications
    try:
        specs = json.loads(chart_specs) if chart_specs else []
    except json.JSONDecodeError as e:
        raise Exception(f"Invalid chart_specs JSON: {e}")
    
    script_runner.notes.append(f"Generating report with {len(specs)} charts")
    
    try:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        timestamp_file = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        html_parts = []
        
        # HTML Header
        html_parts.append(f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>Data Analysis Report - {df_name}</title>
            <script src="https://cdn.plot.ly/plotly-2.26.0.min.js"></script>
            <style>
                * {{ box-sizing: border-box; margin: 0; padding: 0; }}
                body {{ 
                    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', sans-serif;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    padding: 20px;
                    line-height: 1.6;
                }}
                .container {{ 
                    max-width: 1400px; 
                    margin: 0 auto; 
                    background: white; 
                    border-radius: 12px; 
                    box-shadow: 0 20px 60px rgba(0,0,0,0.3);
                    overflow: hidden;
                }}
                .header {{ 
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 40px;
                    text-align: center;
                }}
                .header h1 {{ font-size: 2.5em; margin-bottom: 10px; }}
                .header .meta {{ opacity: 0.9; font-size: 0.95em; }}
                .content {{ padding: 40px; }}
                
                .section {{ margin: 40px 0; }}
                .section-title {{ 
                    font-size: 1.8em; 
                    color: #2c3e50; 
                    margin-bottom: 20px;
                    padding-bottom: 10px;
                    border-bottom: 3px solid #3498db;
                }}
                
                .exec-summary {{ 
                    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
                    padding: 30px;
                    border-radius: 8px;
                    border-left: 5px solid #3498db;
                    margin: 30px 0;
                }}
                
                .insight-box {{ 
                    background: #fff3cd;
                    border-left: 5px solid #ffc107;
                    padding: 20px;
                    margin: 15px 0;
                    border-radius: 5px;
                }}
                
                .recommendation-box {{ 
                    background: #d4edda;
                    border-left: 5px solid #28a745;
                    padding: 20px;
                    margin: 15px 0;
                    border-radius: 5px;
                }}
                
                .warning-box {{ 
                    background: #f8d7da;
                    border-left: 5px solid #dc3545;
                    padding: 20px;
                    margin: 15px 0;
                    border-radius: 5px;
                }}
                
                .stat-grid {{ 
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
                    gap: 20px;
                    margin: 30px 0;
                }}
                
                .stat-card {{ 
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 25px;
                    border-radius: 10px;
                    text-align: center;
                    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                    transition: transform 0.2s;
                }}
                
                .stat-card:hover {{ transform: translateY(-5px); }}
                .stat-value {{ font-size: 2.5em; font-weight: bold; margin: 10px 0; }}
                .stat-label {{ opacity: 0.9; font-size: 0.9em; }}
                
                .chart-section {{ 
                    background: #f8f9fa;
                    padding: 30px;
                    margin: 30px 0;
                    border-radius: 10px;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.05);
                }}
                
                .chart-container {{
                    min-height: 400px;
                    width: 100%;
                    margin: 20px 0;
                }}
                
                .chart-title {{ font-size: 1.4em; color: #2c3e50; margin-bottom: 10px; font-weight: 600; }}
                .chart-caption {{ color: #666; font-style: italic; margin-bottom: 20px; font-size: 0.95em; }}
                
                table {{ 
                    width: 100%;
                    border-collapse: collapse;
                    margin: 20px 0;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                    background: white;
                }}
                
                th, td {{ 
                    padding: 15px;
                    text-align: left;
                    border-bottom: 1px solid #ddd;
                }}
                
                th {{ 
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    font-weight: 600;
                }}
                
                tr:hover {{ background: #f1f3f5; }}
                
                .toggle-section {{ 
                    background: #e9ecef;
                    padding: 15px;
                    margin: 20px 0;
                    border-radius: 5px;
                    cursor: pointer;
                    user-select: none;
                }}
                
                .toggle-section:hover {{ background: #dee2e6; }}
                
                .toggle-content {{ 
                    display: none;
                    padding: 20px;
                    background: white;
                    border-radius: 5px;
                    margin-top: 10px;
                }}
                
                ul {{ margin-left: 20px; }}
                li {{ margin: 10px 0; }}
                
                @media print {{
                    body {{ background: white; }}
                    .container {{ box-shadow: none; }}
                }}
            </style>
            <script>
                function toggleSection(id) {{
                    var content = document.getElementById(id);
                    if (content.style.display === 'block') {{
                        content.style.display = 'none';
                    }} else {{
                        content.style.display = 'block';
                    }}
                }}
            </script>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>📊 Data Analysis Report</h1>
                    <div class="meta">
                        <p><strong>Dataset:</strong> {df_name}</p>
                        <p><strong>Generated:</strong> {timestamp}</p>
                    </div>
                </div>
                <div class="content">
        """)

        # Executive Summary
        if executive_summary and executive_summary.strip():
            summary_html = markdown_to_html(executive_summary)
            summary_html = summary_html.replace('\n', '<br>')
            html_parts.append(f"""
                <div class="section">
                    <h2 class="section-title">📋 Executive Summary</h2>
                    <div class="exec-summary">
                        {summary_html}
                    </div>
                </div>
            """)

        # Key Insights
        if key_insights and key_insights.strip():
            insights_html = markdown_to_html(key_insights)
            insights_html = insights_html.replace('\n', '<br>').replace('•', '✓')
            html_parts.append(f"""
                <div class="section">
                    <h2 class="section-title">💡 Key Insights</h2>
                    <div class="insight-box">
                        {insights_html}
                    </div>
                </div>
            """)

        # Dataset Overview
        completeness = ((1 - df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100)
        html_parts.append(f"""
            <div class="section">
                <h2 class="section-title">📊 Dataset Overview</h2>
                <div class="stat-grid">
                    <div class="stat-card">
                        <div class="stat-label">Total Records</div>
                        <div class="stat-value">{df.shape[0]:,}</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-label">Features</div>
                        <div class="stat-value">{df.shape[1]}</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-label">Data Size</div>
                        <div class="stat-value">{df.memory_usage(deep=True).sum() / 1024**2:.1f} MB</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-label">Completeness</div>
                        <div class="stat-value">{completeness:.1f}%</div>
                    </div>
                </div>
            </div>
        """)

        # VISUALIZATIONS - GENERATE ON THE FLY
        if specs:
            html_parts.append("""
                <div class="section">
                    <h2 class="section-title">📈 Visual Analysis</h2>
            """)
            
            for i, spec in enumerate(specs, 1):
                try:
                    chart_type = spec.get('type', 'scatter')
                    x_col = spec.get('x')
                    y_col = spec.get('y')
                    color_col = spec.get('color')
                    title = spec.get('title', f'Chart {i}')
                    caption = spec.get('caption', '')
                    
                    # Generate chart based on type
                    fig = None
                    if chart_type == 'scatter':
                        fig = px.scatter(df, x=x_col, y=y_col, color=color_col, title=title)
                    elif chart_type == 'bar':
                        if not x_col or not y_col:
                            script_runner.notes.append("Bar chart skip: Missing x or y column for aggregation.")
                            continue
                        agg_df = df.groupby(x_col)[y_col].mean().reset_index()
                        agg_df.columns = [x_col, y_col]
                        fig = px.bar(agg_df, x=x_col, y=y_col, color=x_col, title=title)
                        fig.update_traces(opacity=1.0, marker_opacity=1.0)

                    elif chart_type == 'line':
                        agg_df = df.groupby(x_col)[y_col].mean().reset_index()
                        agg_df.columns = [x_col, y_col]
                        fig = px.line(agg_df, x=x_col, y=y_col, color=color_col, title=title)
                    elif chart_type == 'histogram':
                        fig = px.histogram(df, x=x_col, color=color_col, title=title)
                    elif chart_type == 'box':
                        fig = px.box(df, x=x_col, y=y_col, color=color_col, title=title)
                    elif chart_type == 'heatmap':
                        # For heatmap, assume we want correlation matrix
                        numeric_cols = df.select_dtypes(include=[np.number]).columns
                        corr_matrix = df[numeric_cols].corr()
                        fig = px.imshow(corr_matrix, title=title, text_auto=True)
                    elif chart_type == 'pie':
                        fig = px.pie(df, names=x_col, title=title)
                    else:
                        script_runner.notes.append(f"Unknown chart type: {chart_type}")
                        continue
                    
                    if fig:
                        # Style the chart
                        fig.update_layout(
                            template='plotly_white',
                            font=dict(size=12),
                            showlegend=True
                        )
                        
                        # Force all data to plain arrays (not binary)
                        # Convert figure to dict, modify it, then recreate
                        fig_dict = fig.to_dict()
                        
                        for trace in fig_dict.get('data', []):
                            # trace is now a regular dict
                            for key in ['x', 'y', 'z', 'values', 'labels', 'customdata', 'marker']:
                                if key in trace:
                                    val = trace[key]
                                    
                                    # Skip if it's already a list of strings
                                    if isinstance(val, list) and len(val) > 0 and isinstance(val[0], str):
                                        continue
                                    
                                    # Handle dict with bdata (binary encoded)
                                    if isinstance(val, dict):
                                        if 'bdata' in val:
                                            try:
                                                # Convert binary to regular list - decode base64
                                                import base64
                                                import struct
                                                dtype = val.get('dtype', 'f8')
                                                bdata = base64.b64decode(val['bdata'])
                                                
                                                # Determine format based on dtype
                                                if dtype == 'i4':  # 32-bit int
                                                    fmt = 'i'
                                                    size = 4
                                                elif dtype == 'i1':  # 8-bit int
                                                    fmt = 'b'
                                                    size = 1
                                                elif dtype == 'i2':  # 16-bit int
                                                    fmt = 'h'
                                                    size = 2
                                                elif dtype == 'i8':  # 64-bit int
                                                    fmt = 'q'
                                                    size = 8
                                                elif dtype == 'f8':  # 64-bit float
                                                    fmt = 'd'
                                                    size = 8
                                                elif dtype == 'f4':  # 32-bit float
                                                    fmt = 'f'
                                                    size = 4
                                                else:
                                                    # Unknown dtype, skip
                                                    script_runner.notes.append(f"Unknown dtype: {dtype}, skipping decode")
                                                    continue
                                                
                                                # Calculate count and check if buffer is valid
                                                if len(bdata) % size != 0:
                                                    script_runner.notes.append(f"Buffer size mismatch: {len(bdata)} bytes for size {size}")
                                                    # Try to unpack as many complete values as possible
                                                    count = len(bdata) // size
                                                    bdata = bdata[:count * size]  # Trim to valid size
                                                else:
                                                    count = len(bdata) // size
                                                
                                                # Unpack binary data
                                                if count > 0:
                                                    values = struct.unpack(f'{count}{fmt}', bdata)
                                                    trace[key] = list(values)
                                                else:
                                                    trace[key] = []
                                                    
                                            except Exception as e:
                                                script_runner.notes.append(f"Error decoding {key}: {e}")
                                                # Leave original value unchanged if decode fails
                                                pass
                                        continue
                                    
                                    # Handle numpy arrays or similar
                                    if hasattr(val, 'tolist'):
                                        try:
                                            trace[key] = val.tolist()
                                        except:
                                            pass
                        
                        # Recreate figure from modified dict
                        import plotly.graph_objects as go
                        fig = go.Figure(fig_dict)
                        
                        # Convert to HTML
                        chart_html = fig.to_html(include_plotlyjs=False, config={'displayModeBar': True})
                        
                        # Extract body content
                        if '<body>' in chart_html:
                            start = chart_html.find('<body>') + 6
                            end = chart_html.find('</body>')
                            chart_html = chart_html[start:end].strip()
                        
                        # Add to report
                        title_html = markdown_to_html(title)
                        caption_html = markdown_to_html(caption)
                        
                        html_parts.append(f"""
                            <div class="chart-section">
                                <h3 class="chart-title">{title_html}</h3>
                                <p class="chart-caption">{caption_html}</p>
                                <div class="chart-container">
                                    {chart_html}
                                </div>
                            </div>
                        """)
                        
                        script_runner.notes.append(f"Generated chart {i}: {title}")
                    
                except Exception as e:
                    script_runner.notes.append(f"Error generating chart {i}: {e}")
                    html_parts.append(f"""
                        <div class="chart-section">
                            <h3 class="chart-title">Chart {i} - Error</h3>
                            <p class="chart-caption">Could not generate chart: {str(e)}</p>
                        </div>
                    """)
            
            html_parts.append("</div>")

        # Recommendations
        if recommendations and recommendations.strip():
            recs_html = markdown_to_html(recommendations)
            recs_html = recs_html.replace('\n', '<br>').replace('•', '▸')
            html_parts.append(f"""
                <div class="section">
                    <h2 class="section-title">🎯 Recommendations</h2>
                    <div class="recommendation-box">
                        {recs_html}
                    </div>
                </div>
            """)

        # Technical Details (Collapsible)
        has_technical = (data_quality_issues and data_quality_issues.strip()) or \
                       (technical_notes and technical_notes.strip())
        
        if has_technical:
            html_parts.append("""
                <div class="section">
                    <h2 class="section-title">🔧 Technical Details</h2>
                    <div class="toggle-section" onclick="toggleSection('technical')">
                        <strong>▼ Click to expand technical documentation</strong>
                    </div>
                    <div id="technical" class="toggle-content">
            """)
            
            if data_quality_issues and data_quality_issues.strip():
                issues_html = markdown_to_html(data_quality_issues)
                issues_html = issues_html.replace('\n', '<br>').replace('•', '⚠')
                html_parts.append(f"""
                    <h3>Data Quality Issues</h3>
                    <div class='warning-box'>{issues_html}</div>
                """)
            
            
            if technical_notes and technical_notes.strip():
                tech_html = markdown_to_html(technical_notes)
                tech_html = tech_html.replace('\n', '<br>')
                html_parts.append(f"<h3>Methodology</h3><p>{tech_html}</p>")
            
            # Data structure table
            html_parts.append("""
                <h3>Data Structure</h3>
                <table>
                    <tr>
                        <th>Column</th>
                        <th>Type</th>
                        <th>Non-Null</th>
                        <th>Missing</th>
                    </tr>
            """)
            
            for col in df.columns:
                null_count = df[col].isnull().sum()
                non_null = len(df) - null_count
                null_pct = (null_count / len(df) * 100) if len(df) > 0 else 0
                html_parts.append(f"""
                    <tr>
                        <td><strong>{col}</strong></td>
                        <td>{df[col].dtype}</td>
                        <td>{non_null:,}</td>
                        <td>{null_count:,} ({null_pct:.1f}%)</td>
                    </tr>
                """)
            
            html_parts.append("</table></div></div>")

        # Footer
        html_parts.append("""
                </div>
            </div>
        </body>
        </html>
        """)

        full_html = ''.join(html_parts)
        script_runner.notes.append(f"✅ Report HTML content generated successfully ({len(full_html):,} bytes).")
        return full_html

    except Exception as e:
        error_msg = f"❌ Error generating report: {str(e)}"
        script_runner.notes.append(error_msg)
        import traceback
        script_runner.notes.append(traceback.format_exc())
        raise Exception(error_msg) from e
    
   

@mcp.tool()
def intelligent_core_preprocessing(
    df_name: str,
    target_column: str,
    drop_columns: List[str] = [],
    test_size: float = 0.2,
    random_state: int = 42,
    eda_results: str = None
) -> str:
    """
    Stateful preprocessing with Smart Outlier Clipping.
    Only clips columns flagged by EDA to ensure universal compatibility.
    """
    try:
        if df_name not in script_runner.data:
            raise ValueError(f"DataFrame '{df_name}' not found")
        
        df = script_runner.data[df_name].copy()
        eda = json.loads(eda_results) if eda_results else {}
        
        # 1. DROP NOISE (IDs, Names, etc.)
        df.drop(columns=[c for c in drop_columns if c in df.columns], inplace=True)

        # Add this inside intelligent_core_preprocessing BEFORE the split
        # Drop any columns that are still objects or datetime (ML models can't use them)
        cols_to_drop = df.select_dtypes(include=['datetime64', 'object']).columns
        df.drop(columns=cols_to_drop, inplace=True)
        
        # 2. SMART OUTLIER CLIPPING (The Range Fix)
        # We only clip columns that EDA flagged as having >5% outliers
        outlier_cols = eda.get('quality_issues', {}).get('outlier_columns', [])
        for col in outlier_cols:
            if col in df.columns and col != target_column:
                if pd.api.types.is_numeric_dtype(df[col]):
                    lower_limit = df[col].quantile(0.02)
                    upper_limit = df[col].quantile(0.98)
                    df[col] = df[col].clip(lower=lower_limit, upper=upper_limit)

        # 3. SPLIT DATA
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        target_analysis = eda.get('target_analysis', {})
        use_stratify = y if target_analysis.get('type') == 'classification' else None
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=use_stratify
        )

        # 4. CATEGORICAL ENCODING (Stateful)
        categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            le = LabelEncoder()
            X_train[col] = le.fit_transform(X_train[col].astype(str))
            X_test[col] = le.transform(X_test[col].astype(str))
            script_runner.data[f'label_encoder_{col}'] = le

        # 5. TARGET ENCODING (For Classification)
        if target_analysis.get('type') == 'classification':
            if not pd.api.types.is_numeric_dtype(y_train):
                tle = LabelEncoder()
                y_train = tle.fit_transform(y_train)
                y_test = tle.transform(y_test)
                script_runner.data['target_encoder'] = tle

        # 6. PERSIST DATA
        script_runner.data['X_train_base'] = X_train
        script_runner.data['X_test_base'] = X_test
        script_runner.data['y_train_base'] = y_train
        script_runner.data['y_test_base'] = y_test

        return json.dumps({
            "status": "success",
            "feature_names": list(X_train.columns),
            "clipped_columns": outlier_cols,
            "message": f"Successfully preprocessed {df_name}. Clipped outliers in: {outlier_cols}"
        })
        
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})

@mcp.tool()
def train_and_evaluate_model(
    model_name: str,
    X_train_name: str,
    X_test_name: str,
    y_train_name: str,
    y_test_name: str,
    df_name: str,
    task_type: str = "classification"
) -> str:
    import time
    from datetime import datetime
    
    try:
        start_time = time.time()
        
        # 0. INITIALIZE DEFAULT VALUES (Prevents "not defined" errors)
        cv_mean = None
        cv_std = None
        cv_scores = []
        actual_task = task_type.lower()
        
        # 1. LOAD DATA
        X_train = script_runner.data[X_train_name].copy()
        X_test = script_runner.data[X_test_name].copy()
        y_train = script_runner.data[y_train_name].copy()
        y_test = script_runner.data[y_test_name].copy()

        # UNIVERSAL GUARD: Drop Dates/Objects
        X_train = X_train.select_dtypes(include=[np.number, 'bool'])
        X_test = X_test[X_train.columns]

        # UNIVERSAL GUARD: Auto-correct task type
        unique_y = len(np.unique(y_train))
        if pd.api.types.is_float_dtype(y_train) and unique_y > 20:
            actual_task = "regression"

        # 2. SCALING
        SCALING_REQUIRED = {'Logistic Regression', 'Linear Regression', 'Support Vector Machines (SVM)', 'K-Nearest Neighbors (KNN)'}
        scaler = None
        scaled = False
        if model_name in SCALING_REQUIRED:
            scaler = StandardScaler()
            X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
            X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
            scaled = True

        # 3. INITIALIZE MODEL
        MODEL_MAP = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest Classifier': RandomForestClassifier(random_state=42, n_estimators=100),
            'XGBoost': xgb.XGBClassifier(random_state=42) if actual_task == "classification" else xgb.XGBRegressor(random_state=42),
            'Support Vector Machines (SVM)': sklearn.svm.SVC(random_state=42, probability=True),
            'Linear Regression': LinearRegression(),
            'Random Forest Regressor': RandomForestRegressor(random_state=42, n_estimators=100),
            'Gradient Boosting Regressor (LightGBM)': lgb.LGBMRegressor(random_state=42, verbose=-1)
        }
        model = MODEL_MAP[model_name]
        
        # 4. CROSS VALIDATION (The "cv_mean" source)
        try:
            scoring = 'f1_weighted' if actual_task == "classification" else 'neg_root_mean_squared_error'
            cv_results = cross_val_score(model, X_train, y_train, cv=5, scoring=scoring)
            if actual_task == "regression":
                cv_results = -cv_results
            cv_mean = float(np.mean(cv_results))
            cv_std = float(np.std(cv_results))
        except Exception as e:
            logger.warning(f"CV Failed: {str(e)}")

        # 5. TRAINING & EVALUATION
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        metrics = {}
        if actual_task == "classification":
            metrics = {
                'accuracy': float(accuracy_score(y_test, y_pred)),
                'f1_score': float(f1_score(y_test, y_pred, average='weighted', zero_division=0))
            }
            primary_metric = metrics['f1_score']
        else:
            metrics = {
                'rmse': float(np.sqrt(mean_squared_error(y_test, y_pred))),
                'mae': float(mean_absolute_error(y_test, y_pred)),
                'r2_score': float(r2_score(y_test, y_pred))
            }
            primary_metric = metrics['rmse']

        # 6. PERSISTENCE
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = MODELS_DIR / f"{df_name}_{model_name.replace(' ', '_')}_{timestamp}.pkl"
        
        model_bundle = {
            'model': model, 'scaler': scaler, 'feature_names': X_train.columns.tolist(),
            'model_name': model_name, 'task_type': actual_task, 'scaled': scaled,
            'rmse': metrics.get('rmse'), 'mae': metrics.get('mae'),
            'is_non_negative': bool(np.min(y_train) >= 0), 'metrics': metrics
        }
        joblib.dump(model_bundle, model_path)
        
        # 7. FINAL RETURN (Ensures comparison node gets what it needs)
        return json.dumps({
            "status": "success",
            "model_name": model_name,
            "model_path": str(model_path),
            "metrics": metrics,
            "primary_metric": float(primary_metric),
            "primary_metric_name": "f1_score" if actual_task == "classification" else "rmse",
            "task_type": actual_task,
            "cross_validation": {"mean": cv_mean, "std": cv_std}
        }, indent=2)

    except Exception as e:
        return json.dumps({"status": "failed", "error": str(e)})

@mcp.tool()
def compare_models_and_select_best(
    iteration_results: List[str],
    task_type: str = "classification"
) -> str:
    """
    Accepts a dynamic list of results from a Dify Iteration loop.
    Compares metrics and selects the best model for the registry.
    """
    try:
        # 1. Parse all results from the loop
        results = []
        for res in iteration_results:
            try:
                data = json.loads(res)
                if data.get('status') == 'success':
                    results.append(data)
            except:
                continue
        
        if not results:
            raise ValueError("No successful models found in iteration results.")

        # 2. Selection Logic (The Quality Gate)
        # For Classification, we prioritize high F1-score to handle potential imbalance
        # For Regression, we prioritize the lowest RMSE
        if task_type == "classification":
            best_model = max(results, key=lambda x: x['primary_metric'])
            metric_name = "F1-Score"
        else:
            best_model = min(results, key=lambda x: x['primary_metric'])
            metric_name = "RMSE"

        # 3. Overfitting Detection
        # We compare the Test score against the Cross-Validation mean
        recommendations = [f"✅ Best Model: {best_model['model_name']} ({metric_name}: {best_model['primary_metric']:.4f})"]
        
        cv_mean = best_model.get('cross_validation', {}).get('mean')
        if cv_mean:
            diff = abs(best_model['primary_metric'] - cv_mean)
            if diff > 0.15: # 15% threshold for warning
                recommendations.append(f"⚠️ Warning: High variance detected (CV: {cv_mean:.2f} vs Test: {best_model['primary_metric']:.2f}). Model may be overfit.")

        # 4. Final Registry (Variable Assigner Target)
        # We save the path to the script_runner so the system 'remembers' it
        script_runner.data['best_model_path'] = best_model['model_path']
        script_runner.data['best_model_name'] = best_model['model_name']

        output = {
            "status": "success",
            "best_model_name": best_model['model_name'],
            "best_model_path": best_model['model_path'],
            "metrics": best_model['metrics'],
            "recommendations": recommendations,
            "comparison_summary": [
                {"name": r['model_name'], "score": r['primary_metric']} for r in results
            ]
        }
        
        return json.dumps(output, indent=2)

    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})
    
@mcp.tool()
def make_prediction(
    model_path: str,
    input_data: str
) -> str:
    """
    ULTIMATE BATCH INFERENCE TOOL:
    Handles single objects, JSON Arrays, and JSON Lines (repaired automatically).
    Ensures numeric types for XGBoost/LightGBM compatibility.
    """
    try:
        # 1. LOAD MODEL BUNDLE
        model_path_obj = Path(model_path)
        if not model_path_obj.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        bundle = joblib.load(model_path_obj)
        model = bundle['model']
        feature_names = bundle['feature_names']
        task_type = str(bundle.get('task_type', 'classification')).lower()
        scaler = bundle.get('scaler')
        scaled = bundle.get('scaled', False)
        
        # 2. PARSE & REPAIR INPUT (Fixes the "}\n{" error)
        input_data = input_data.strip()
        try:
            # Try proper JSON first
            raw_input = json.loads(input_data)
        except json.JSONDecodeError:
            # REPAIR: If it's JSON Lines, wrap in [] and add commas
            if "}\n{" in input_data or "}\r\n{" in input_data:
                # Replace newlines between braces with commas and wrap in brackets
                repaired = "[" + re.sub(r'\}\s*\n\s*\{', '},{', input_data) + "]"
                raw_input = json.loads(repaired)
            else:
                # Try to find anything that looks like JSON inside the string
                cleaned = re.search(r'\[.*\]|\{.*\}', input_data, re.DOTALL)
                if cleaned:
                    raw_input = json.loads(cleaned.group())
                else:
                    raise ValueError("Invalid JSON format.")

        # Ensure we are always working with a list
        inputs = raw_input if isinstance(raw_input, list) else [raw_input]
        
        # 3. BATCH TYPE ENFORCEMENT & ALIGNMENT
        all_processed_rows = []
        for entry in inputs:
            processed_row = {}
            for col in feature_names:
                val = entry.get(col, 0)
                
                # Apply Label Encoders (Stateful)
                encoder_name = f'label_encoder_{col}'
                if encoder_name in script_runner.data:
                    le = script_runner.data[encoder_name]
                    try:
                        val = le.transform([str(val)])[0]
                    except:
                        val = 0 # Default for unknown categories
                
                # FORCE NUMERIC: Critical for XGBoost
                try:
                    processed_row[col] = float(val)
                except:
                    processed_row[col] = 0.0
            all_processed_rows.append(processed_row)

        input_df = pd.DataFrame(all_processed_rows)[feature_names]

        # 4. APPLY SCALING
        if scaled and scaler is not None:
            input_df = pd.DataFrame(scaler.transform(input_df), columns=feature_names)

        # 5. EXECUTE BATCH PREDICTION
        predictions_raw = model.predict(input_df)
        
        # 6. FORMAT RESULTS
        batch_results = []
        
        # Get Probabilities for confidence if classification
        probs_matrix = None
        if task_type == 'classification' and hasattr(model, 'predict_proba'):
            probs_matrix = model.predict_proba(input_df)

        for i, pred_raw in enumerate(predictions_raw):
            item_res = {'prediction': None, 'display_text': ""}
            
            if task_type == 'classification':
                target_encoder = script_runner.data.get('target_encoder')
                if target_encoder and not isinstance(pred_raw, (str, np.str_)):
                    decoded = str(target_encoder.inverse_transform([int(pred_raw)])[0])
                else:
                    decoded = str(pred_raw)
                
                item_res['prediction'] = decoded
                if probs_matrix is not None:
                    conf = float(np.max(probs_matrix[i]))
                    item_res['display_text'] = f"{decoded} (Confidence: {conf:.2%})"
                else:
                    item_res['display_text'] = decoded
            
            else: # REGRESSION
                pred_f = float(pred_raw)
                rmse = float(bundle.get('rmse') or 0)
                mae = float(bundle.get('mae') or (rmse * 0.7))
                
                # Professional Range Logic
                margin = min((mae * 0.8 + rmse * 0.2), abs(pred_f) * 0.25)
                lower, upper = pred_f - margin, pred_f + margin
                
                if bundle.get('is_non_negative', True):
                    pred_f, lower = max(0, pred_f), max(0, lower)
                
                item_res['prediction'] = round(pred_f, 2)
                item_res['display_text'] = f"Est: ${item_res['prediction']:,} (Range: ${round(lower, 2):,} - ${round(upper, 2):,})"
            
            batch_results.append(item_res)

        return json.dumps({
            "status": "success",
            "count": len(batch_results),
            "results": batch_results
        }, indent=2)

    except Exception as e:
        return json.dumps({"status": "error", "error": str(e)})

if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="127.0.0.1", port=8000)