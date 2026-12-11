import base64
import json
import math
import os
import queue
import random
import sqlite3
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

# Import Groq
try:
    from groq import Groq, AuthenticationError, APIConnectionError, RateLimitError
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False


# ==============================================================================
# 1. KONFIGURASI GLOBAL & STANDAR BAKU MUTU
# ==============================================================================
class Config:
    APP_NAME = "JALA"
    APP_TAGLINE = "SMART AQUACULTURE & WATER INTELLIGENCE SYSTEM"
    MQTT_BROKER = "broker.hivemq.com"
    MQTT_PORT = 1883
    DEFAULT_TOPIC_SENSOR = "pond/sensor/data"
    DEFAULT_TOPIC_COMMAND = "pond/motor/cmd"
    DB_PATH = "jala_data.db"
    REFRESH_MS = 1500
    ONLINE_WINDOW = 12
    HISTORY_ROWS = 25
    CHART_MIN = 20
    CHART_MAX = 300
    CHART_DEFAULT = 60

    # Parameter & Batas Aman
    THRESHOLDS = {
        "ph": {"label": "pH Air", "unit": "pH", "min": 7.0, "max": 9.0, "color": "#00D4FF", "fmt": "{:.2f}"},
        "do_val": {"label": "Dissolved Oxygen", "unit": "mg/L", "min": 4.0, "max": 20.0, "color": "#00F5D4", "fmt": "{:.2f}"},
        "temp": {"label": "Suhu Air", "unit": "°C", "min": 26.0, "max": 33.0, "color": "#FFB703", "fmt": "{:.1f}"},
        "tds": {"label": "TDS / Total Dissolved Solids", "unit": "ppm", "min": 10000.0, "max": 35000.0, "color": "#FB8500", "fmt": "{:.0f}"},
        "turb": {"label": "Turbidity", "unit": "NTU", "min": 6.0, "max": 80.0, "color": "#A78BFA", "fmt": "{:.1f}"},
    }


# ==============================================================================
# 2. IDENTITAS VISUAL & CSS
# ==============================================================================
JALA_SVG_LOGO = """
<svg width="64" height="64" viewBox="0 0 120 120" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="jalaBg" x1="10" y1="10" x2="110" y2="110" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#00F5D4"/><stop offset="50%" stop-color="#00BBF9"/><stop offset="100%" stop-color="#005F99"/>
    </linearGradient>
    <filter id="glow" x="-15%" y="-15%" width="130%" height="130%"><feGaussianBlur stdDeviation="3" result="blur"/><feComposite in="SourceGraphic" in2="blur" operator="over"/></filter>
  </defs>
  <rect x="8" y="8" width="104" height="104" rx="26" fill="url(#jalaBg)" fill-opacity="0.18" stroke="url(#jalaBg)" stroke-width="3"/>
  <g stroke="#00F5D4" stroke-width="2" stroke-opacity="0.55"><path d="M60 22 L92 54 L60 86 L28 54 Z"/><path d="M44 38 L76 70"/><path d="M76 38 L44 70"/></g>
  <circle cx="60" cy="22" r="4" fill="#00F5D4" filter="url(#glow)"/><circle cx="92" cy="54" r="4" fill="#00BBF9" filter="url(#glow)"/><circle cx="28" cy="54" r="4" fill="#00BBF9" filter="url(#glow)"/><circle cx="60" cy="54" r="5.5" fill="#FFFFFF" filter="url(#glow)"/>
  <path d="M22 76 C36 66, 48 86, 60 76 C72 66, 84 86, 98 76" stroke="url(#jalaBg)" stroke-width="4.5" stroke-linecap="round"/>
</svg>
"""

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
    html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
    .stApp { background: radial-gradient(circle at 12% 10%, #0d2b3e 0%, #091926 48%, #050d15 100%); color: #e6f4f8; }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;}

    /* Banner */
    .jala-banner { background: linear-gradient(120deg, rgba(0, 187, 249, 0.14) 0%, rgba(0, 245, 212, 0.08) 50%, rgba(13, 43, 62, 0.65) 100%); border: 1px solid rgba(0, 245, 212, 0.25); border-radius: 20px; padding: 18px 26px; margin-bottom: 18px; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 16px; box-shadow: 0 12px 36px rgba(0, 0, 0, 0.35); backdrop-filter: blur(12px); }
    .jala-brand-left { display: flex; align-items: center; gap: 16px; }
    .jala-title { font-size: 34px; font-weight: 800; letter-spacing: 1.5px; margin: 0; line-height: 1.05; background: linear-gradient(90deg, #ffffff 0%, #00f5d4 55%, #00bbf9 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .jala-subtitle { color: #8ecae6; font-size: 12px; font-weight: 600; letter-spacing: 2.2px; margin-top: 4px; text-transform: uppercase; }
    .jala-banner-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .pill-online { background: rgba(0, 245, 212, 0.16); color: #00f5d4; border: 1px solid rgba(0, 245, 212, 0.45); padding: 6px 14px; border-radius: 999px; font-size: 12px; font-weight: 700; }
    .pill-offline { background: rgba(239, 71, 111, 0.16); color: #ff758f; border: 1px solid rgba(239, 71, 111, 0.45); padding: 6px 14px; border-radius: 999px; font-size: 12px; font-weight: 700; }
    .pill-rewind { background: rgba(255, 183, 3, 0.16); color: #FFB703; border: 1px solid rgba(255, 183, 3, 0.45); padding: 6px 14px; border-radius: 999px; font-size: 12px; font-weight: 700; }
    .pill-time { background: rgba(255, 255, 255, 0.06); color: #bde0fe; border: 1px solid rgba(255, 255, 255, 0.12); padding: 6px 14px; border-radius: 999px; font-family: 'JetBrains Mono', monospace; font-size: 12px; }

    /* KPI Cards */
    .kpi-card { background: linear-gradient(160deg, rgba(255, 255, 255, 0.08) 0%, rgba(255, 255, 255, 0.02) 100%); border-radius: 18px; padding: 18px 16px; border: 1px solid rgba(144, 224, 239, 0.18); box-shadow: 0 8px 28px rgba(0, 0, 0, 0.28); height: 100%; }
    .kpi-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
    .kpi-label { color: #90e0ef; font-size: 12px; font-weight: 700; text-transform: uppercase; }
    .kpi-tag-ok { background: rgba(6, 214, 160, 0.18); color: #06d6a0; font-size: 10px; font-weight: 700; padding: 2px 8px; border-radius: 8px; }
    .kpi-tag-crit { background: rgba(239, 71, 111, 0.22); color: #ff6b8b; font-size: 10px; font-weight: 700; padding: 2px 8px; border-radius: 8px; }
    .kpi-value-row { display: flex; align-items: baseline; gap: 6px; }
    .kpi-value { color: #ffffff; font-family: 'JetBrains Mono', monospace; font-size: 30px; font-weight: 700; line-height: 1.1; }
    .kpi-unit { color: #8ecae6; font-size: 13px; font-weight: 600; }
    .kpi-footer { margin-top: 10px; padding-top: 8px; border-top: 1px solid rgba(255, 255, 255, 0.08); display: flex; justify-content: space-between; font-size: 11px; color: #94a3b8; }

    /* Status Cards AI */
    .status-card { border-radius: 18px; padding: 18px 22px; margin: 10px 0 20px 0; height: 100%; display: flex; flex-direction: column; justify-content: center; }
    .status-normal { background: linear-gradient(135deg, rgba(6, 214, 160, 0.22) 0%, rgba(0, 180, 216, 0.14) 100%); border: 1px solid rgba(6, 214, 160, 0.55); }
    .status-waspada { background: linear-gradient(135deg, rgba(255, 183, 3, 0.24) 0%, rgba(251, 133, 0, 0.16) 100%); border: 1px solid rgba(255, 183, 3, 0.65); }
    .status-kritis { background: linear-gradient(135deg, rgba(239, 71, 111, 0.28) 0%, rgba(217, 4, 41, 0.18) 100%); border: 1px solid rgba(239, 71, 111, 0.75); }

    /* Rincian Parameter Grid */
    .param-grid { 
        display: grid; 
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); 
        gap: 16px; 
        margin-top: 15px; 
        margin-bottom: 25px;
    }
    .param-box { 
        background: rgba(255, 255, 255, 0.04); 
        border-radius: 16px; 
        padding: 20px 15px; 
        text-align: center; 
        border: 2px solid; 
        box-shadow: 0 8px 24px rgba(0,0,0,0.2);
    }
    .param-name { font-size: 12px; color: #90e0ef; font-weight: 700; text-transform: uppercase; margin-bottom: 8px; }
    .param-val { font-size: 26px; font-family: 'JetBrains Mono'; font-weight: 700; color: #fff; line-height: 1.2; }
    .param-unit { font-size: 13px; color: #8ecae6; font-weight: 400; }
    .param-range { font-size: 11px; color: #94a3b8; margin-top: 8px; }
    .param-status { font-size: 12px; font-weight: 800; margin-top: 10px; padding: 6px; border-radius: 8px; }

    /* Actuator Status Pill */
    .motor-pill-active { 
        background: linear-gradient(90deg, #06d6a0 0%, #00bbf9 100%); 
        color: #04151f; 
        padding: 14px; 
        border-radius: 12px; 
        text-align: center; 
        font-size: 14px; 
        font-weight: 800; 
        letter-spacing: 1px; 
        box-shadow: 0 4px 15px rgba(0, 187, 249, 0.2);
    }
    
    section[data-testid="stSidebar"] { background: linear-gradient(180deg, #071521 0%, #0b2234 100%); border-right: 1px solid rgba(0, 245, 212, 0.15); }

    /* ========================================================= */
    /* CSS CUSTOM UNTUK CHAT INPUT AGAR TIDAK HITAM              */
    /* ========================================================= */
    [data-testid="stChatInput"] {
        background-color: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(0, 245, 212, 0.4) !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    [data-testid="stChatInput"] > div {
        background-color: transparent !important;
    }
    [data-testid="stChatInput"] textarea {
        color: #e6f4f8 !important;
        background-color: transparent !important;
    }
    [data-testid="stChatInput"] button {
        background-color: rgba(0, 245, 212, 0.1) !important;
        border-radius: 8px;
    }
    [data-testid="stChatInput"] button:hover {
        background-color: rgba(0, 245, 212, 0.3) !important;
    }

    /* ========================================================= */
    /* CSS CUSTOM UNTUK NAVIGASI TAB (RADIO) TANPA LINGKARAN     */
    /* ========================================================= */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        flex-direction: row;
        gap: 24px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        padding-bottom: 0px;
        margin-bottom: 20px;
    }
    /* Menyembunyikan lingkaran radio bawaan Streamlit secara paksa */
    div[data-testid="stRadio"] [data-baseweb="radio"] > div:first-child { display: none !important; }
    div[data-testid="stRadio"] [data-baseweb="radio"] svg { display: none !important; }
    div[data-testid="stRadio"] [data-baseweb="radio"] div[role="radio"] > div:first-child { display: none !important; }
    
    /* Styling label tab */
    div[data-testid="stRadio"] [data-baseweb="radio"] {
        padding: 10px 5px !important;
        background: transparent !important;
        border-bottom: 3px solid transparent;
        transition: all 0.2s ease;
    }
    /* Garis bawah saat tab aktif */
    div[data-testid="stRadio"] [data-baseweb="radio"][data-checked="true"] {
        border-bottom: 3px solid #00F5D4 !important;
    }
    /* Warna teks saat tab tidak aktif */
    div[data-testid="stRadio"] [data-baseweb="radio"] div[data-testid="stMarkdownContainer"] p {
        font-weight: 700 !important;
        font-size: 14px !important;
        color: #94a3b8;
        margin: 0;
    }
    /* Warna teks saat tab aktif */
    div[data-testid="stRadio"] [data-baseweb="radio"][data-checked="true"] div[data-testid="stMarkdownContainer"] p {
        color: #ffffff !important;
    }
</style>
"""


# ==============================================================================
# 3. LOGIKA PENGECEKAN THRESHOLD & DIAGNOSTIK
# ==============================================================================
class WaterIntelligenceEngine:
    @staticmethod
    def evaluate_parameter(key: str, val: float) -> str:
        cfg = Config.THRESHOLDS[key]
        if val < cfg["min"] or val > cfg["max"]:
            return "Tidak Aman"
        return "Aman"

    @classmethod
    def get_threshold_status(cls, ph: float, do_val: float, temp: float, tds: float, turb: float):
        statuses = {
            "ph": cls.evaluate_parameter("ph", ph),
            "do_val": cls.evaluate_parameter("do_val", do_val),
            "temp": cls.evaluate_parameter("temp", temp),
            "tds": cls.evaluate_parameter("tds", tds),
            "turb": cls.evaluate_parameter("turb", turb),
        }
        overall = "Aman" if all(s == "Aman" for s in statuses.values()) else "Tidak Aman"
        return statuses, overall


# ==============================================================================
# 4. PENGELOLA DATABASE
# ==============================================================================
class Database:
    def __init__(self, path: str):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS sensor_data (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                ph        REAL,
                do_val    REAL,
                temp      REAL,
                tds       REAL,
                turb      REAL,
                ai_label  TEXT,
                status    TEXT
            )
        """)
        self.conn.commit()

    def insert(self, data: dict):
        ph = float(data.get("ph") or 0.0)
        do_val = float(data.get("do") or 0.0)
        temp = float(data.get("temperature") or data.get("temp") or 0.0)
        tds = float(data.get("tds") or 0.0)
        turb = float(data.get("turbidity") or data.get("turb") or 0.0)
        ai_label = str(data.get("ai_label") or "Unknown")
        
        _, overall_threshold_status = WaterIntelligenceEngine.get_threshold_status(ph, do_val, temp, tds, turb)
        ts = datetime.now().isoformat(timespec="seconds")

        self.conn.execute(
            """
            INSERT INTO sensor_data (timestamp, ph, do_val, temp, tds, turb, ai_label, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, ph, do_val, temp, tds, turb, ai_label, overall_threshold_status),
        )
        self.conn.commit()

    def history(self, limit: int, end_time: str = None) -> pd.DataFrame:
        if end_time:
            query = f"SELECT * FROM sensor_data WHERE timestamp <= '{end_time}' ORDER BY id DESC LIMIT {int(limit)}"
        else:
            query = f"SELECT * FROM sensor_data ORDER BY id DESC LIMIT {int(limit)}"
        
        df = pd.read_sql_query(query, self.conn)
        return df.iloc[::-1].reset_index(drop=True)

    def count(self) -> int:
        return int(pd.read_sql_query("SELECT COUNT(*) AS n FROM sensor_data", self.conn).iloc[0]["n"])

    def clear(self):
        self.conn.execute("DELETE FROM sensor_data")
        self.conn.commit()


# ==============================================================================
# 5. JEMBATAN KOMUNIKASI MQTT
# ==============================================================================
class MqttBridge:
    def __init__(self, broker: str, port: int, topic_sensor: str, topic_command: str):
        self.broker = broker
        self.port = port
        self.topic_sensor = topic_sensor
        self.topic_command = topic_command
        self.queue = queue.Queue()
        self.connected = False
        self.last_msg = 0.0
        self.last_data = {}
        self.error_msg = ""

        if not MQTT_AVAILABLE:
            self.error_msg = "Library paho-mqtt belum terpasang."
            return

        try:
            self.client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION1)
        except AttributeError:
            self.client = mqtt.Client()

        self.client.reconnect_delay_set(min_delay=1, max_delay=5)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        
        try:
            self.client.connect(broker, port, 60)
            self.client.loop_start()
        except Exception as exc:
            self.error_msg = str(exc)

    def update_topics(self, new_sensor: str, new_command: str):
        if new_sensor != self.topic_sensor and MQTT_AVAILABLE and self.connected:
            try:
                self.client.unsubscribe(self.topic_sensor)
                self.client.subscribe(new_sensor, qos=1)
            except Exception:
                pass
        self.topic_sensor = new_sensor
        self.topic_command = new_command

    def _on_connect(self, client, userdata, flags, rc):
        self.connected = (rc == 0)
        if self.connected:
            client.subscribe(self.topic_sensor, qos=1)

    def _on_disconnect(self, client, userdata, rc):
        self.connected = False

    def _on_message(self, client, userdata, msg):
        try:
            data = json.loads(msg.payload.decode("utf-8"))
            self.last_msg = time.time()
            self.last_data = data
            self.queue.put(data)
        except Exception:
            pass

    def is_online(self) -> bool:
        return self.connected and (time.time() - self.last_msg < Config.ONLINE_WINDOW)

    def drain_to(self, db: Database):
        while not self.queue.empty():
            try:
                db.insert(self.queue.get_nowait())
            except queue.Empty:
                break

    def send(self, command: dict) -> bool:
        if not self.connected:
            return False
        try:
            info = self.client.publish(self.topic_command, json.dumps(command), qos=0)
            return info.rc == mqtt.MQTT_ERR_SUCCESS
        except Exception:
            return False


@st.cache_resource
def get_db(): return Database(Config.DB_PATH)

@st.cache_resource
def get_mqtt():
    return MqttBridge(Config.MQTT_BROKER, Config.MQTT_PORT, Config.DEFAULT_TOPIC_SENSOR, Config.DEFAULT_TOPIC_COMMAND)


# ==============================================================================
# 6. RENDERER
# ==============================================================================
class Renderer:
    @staticmethod
    def build_trend_chart(df: pd.DataFrame, x_col: str, param_key: str):
        meta = Config.THRESHOLDS[param_key]
        fig = go.Figure()

        fig.add_hrect(y0=meta["min"], y1=meta["max"], fillcolor="rgba(6, 214, 160, 0.10)", line_width=0, annotation_text="Zona Aman", annotation_position="top left", annotation_font=dict(size=10, color="#06d6a0"))
        fig.add_hline(y=meta["min"], line_dash="dot", line_color="rgba(6, 214, 160, 0.55)", line_width=1.2)
        fig.add_hline(y=meta["max"], line_dash="dot", line_color="rgba(255, 183, 3, 0.65)", line_width=1.2)

        fig.add_trace(go.Scatter(
            x=df[x_col], y=df[param_key], mode="lines+markers",
            line=dict(color=meta["color"], width=2.8, shape="spline"),
            marker=dict(size=5, color=meta["color"]),
            fill="tozeroy", fillcolor=f"rgba({int(meta['color'][1:3],16)}, {int(meta['color'][3:5],16)}, {int(meta['color'][5:7],16)}, 0.14)",
            name=meta["label"], hovertemplate=f"<b>%{{x}}</b><br>{meta['label']}: %{{y}} {meta['unit']}<extra></extra>",
        ))

        fig.update_layout(
            title=dict(text=f"{meta['label']} ({meta['unit']})", font=dict(color="#e6f4f8", size=15)),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.025)", font=dict(color="#cbd5e1", size=11),
            xaxis=dict(gridcolor="rgba(255,255,255,0.06)", showline=False, title=None),
            yaxis=dict(gridcolor="rgba(255,255,255,0.06)", title=dict(text=meta["unit"], font=dict(color="#90e0ef"))),
            margin=dict(l=46, r=18, t=42, b=28), height=275, showlegend=False, hovermode="x unified",
        )
        return fig

    @staticmethod
    def render_kpi_card(param_key: str, current_val: float, prev_val: float):
        meta = Config.THRESHOLDS[param_key]
        status = WaterIntelligenceEngine.evaluate_parameter(param_key, current_val)
        delta = current_val - prev_val
        delta_sign = "+" if delta > 0 else ""
        delta_str = f"{delta_sign}{delta:.2f}" if param_key in ("ph", "do_val", "temp") else f"{delta_sign}{delta:.1f}"

        tag_cls, tag_txt = ("kpi-tag-ok", "AMAN") if status == "Aman" else ("kpi-tag-crit", "TIDAK AMAN")
        ideal_range = f"Aman: {meta['min']:g} - {meta['max']:g}"

        return f"""<div class="kpi-card">
<div class="kpi-top"><span class="kpi-label">{meta['label']}</span><span class="{tag_cls}">{tag_txt}</span></div>
<div class="kpi-value-row"><span class="kpi-value">{meta['fmt'].format(current_val)}</span><span class="kpi-unit">{meta['unit']}</span></div>
<div class="kpi-footer"><span>Δ {delta_str}</span><span>{ideal_range}</span></div>
</div>"""


# ==============================================================================
# 7. DASHBOARD UTAMA
# ==============================================================================
class JalaDashboard:
    def __init__(self):
        st.set_page_config(page_title="JALA Monitor", page_icon="🌊", layout="wide")
        st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
        self.db = get_db()
        self.mqtt = get_mqtt()

        if "cmd_log" not in st.session_state: st.session_state.cmd_log = []
        if "live_refresh" not in st.session_state: st.session_state.live_refresh = True
        if "ai_messages" not in st.session_state: st.session_state.ai_messages = []
        
        # State untuk antrean AI
        if "ai_processing" not in st.session_state: st.session_state.ai_processing = False
        if "pending_payload" not in st.session_state: st.session_state.pending_payload = None

        # State untuk Rewind
        if "rewind_mode" not in st.session_state: st.session_state.rewind_mode = False

    def render(self):
        chart_limit, refresh_ms, rewind_time_str = self._render_sidebar()

        # MATIKAN AUTO-REFRESH JIKA AI SEDANG MEMPROSES ATAU REWIND AKTIF
        if st.session_state.live_refresh and not st.session_state.ai_processing and not st.session_state.rewind_mode:
            st_autorefresh(interval=refresh_ms, key="jala_autorefresh")

        self.mqtt.drain_to(self.db)
        self._render_header()

        # Ambil Data (Live atau Rewind)
        df = self.db.history(chart_limit, end_time=rewind_time_str)
        
        if df.empty:
            st.warning("📡 **Belum ada data sensor masuk pada waktu tersebut.** Coba atur ulang waktu rewind atau pastikan ESP32 terhubung.")
            st.stop()

        self._render_kpi_cards(df)
        self._render_ai_diagnostic_panel(df)

        # MENGGUNAKAN RADIO SEBAGAI TAB (Agar tidak reset saat chat)
        tabs = ["📈 Grafik Real-Time", "🎛️ Kontrol Aktuator", "📊 Log & Statistik", "🤖 Asisten AI JALA"]
        active_tab = st.radio("Navigation", tabs, horizontal=True, label_visibility="collapsed")
        
        if active_tab == tabs[0]: self._render_charts(df)
        elif active_tab == tabs[1]: self._render_actuator_control()
        elif active_tab == tabs[2]: self._render_analytics_and_logs(df)
        elif active_tab == tabs[3]: self._render_ai_assistant(df)

    def _render_sidebar(self):
        rewind_time_str = None
        with st.sidebar:
            st.markdown(f"""<div style="display:flex;align-items:center;gap:12px;margin-bottom:8px;">
{JALA_SVG_LOGO}<div><div style="font-size:22px;font-weight:800;color:#ffffff;letter-spacing:1px;">JALA</div><div style="font-size:11px;color:#00f5d4;font-weight:600;">EDGE-AI AQUACULTURE</div></div>
</div>""", unsafe_allow_html=True)
            st.divider()
            
            # --- REWIND MODE TOGGLE ---
            st.session_state.rewind_mode = st.toggle("🕰️ Mode Rewind Data", value=st.session_state.rewind_mode, help="Aktifkan untuk melihat data historis pada jam tertentu.")
            
            if st.session_state.rewind_mode:
                st.info("Auto-Refresh dimatikan. Data dikunci pada waktu yang dipilih.")
                col_date, col_time = st.columns(2)
                with col_date:
                    rewind_date = st.date_input("Tanggal", value=datetime.now().date())
                with col_time:
                    rewind_time = st.time_input("Waktu", value=datetime.now().time())
                
                # Gabungkan tanggal dan waktu
                dt_target = datetime.combine(rewind_date, rewind_time)
                rewind_time_str = dt_target.isoformat(timespec="seconds")
                
                # Tampilkan info waktu yang dipilih
                st.caption(f"Data hingga: **{dt_target.strftime('%d %b %Y, %H:%M')}**")
            else:
                st.session_state.live_refresh = st.toggle("Auto-Refresh Real-Time", value=st.session_state.live_refresh)
            
            refresh_ms = st.select_slider("Interval Refresh", options=[1000, 1500, 2000, 3000], value=Config.REFRESH_MS, format_func=lambda x: f"{x/1000:.1f} dtk", disabled=st.session_state.rewind_mode)
            
            st.divider()
            with st.expander("🔌 Konfigurasi Topik MQTT", expanded=False):
                t_sensor = st.text_input("Topic Sensor", value=self.mqtt.topic_sensor)
                t_cmd = st.text_input("Topic Command", value=self.mqtt.topic_command)
                self.mqtt.update_topics(t_sensor.strip(), t_cmd.strip())
            with st.expander("🎨 Tampilan Grafik", expanded=False):
                chart_limit = st.slider("Jumlah Titik Grafik", Config.CHART_MIN, Config.CHART_MAX, Config.CHART_DEFAULT, 10)

            st.divider()
            c_stat1, c_stat2 = st.columns(2)
            c_stat1.metric("Total Log", f"{self.db.count():,}")
            c_stat2.metric("Status MQTT", "ONLINE" if self.mqtt.is_online() else "OFFLINE")

            if st.button("⬇️ Siapkan Export CSV", use_container_width=True):
                df_all = self.db.history(10000)
                st.session_state.csv_data = df_all.to_csv(index=False).encode("utf-8")
            if "csv_data" in st.session_state:
                st.download_button(label="📥 Unduh File CSV", data=st.session_state.csv_data, file_name=f"jala_data_{datetime.now():%Y%m%d}.csv", mime="text/csv", use_container_width=True)

            if st.button("🗑️ Reset Database", use_container_width=True):
                self.db.clear()
                if "csv_data" in st.session_state: del st.session_state.csv_data
                st.rerun()

            st.divider()
            if GROQ_AVAILABLE:
                st.success("✅ Groq API Siap")
            else:
                st.error("❌ Groq belum terinstal")
        return chart_limit, refresh_ms, rewind_time_str

    def _render_header(self):
        conn_badge = '<span class="pill-online">● ESP32 MQTT ONLINE</span>' if self.mqtt.is_online() else '<span class="pill-offline">● ESP32 MQTT OFFLINE</span>'
        if st.session_state.rewind_mode:
            conn_badge = '<span class="pill-rewind">⏪ REWIND MODE AKTIF</span>'
            
        now_str = datetime.now().strftime("%d %b %Y • %H:%M:%S WIB")
        st.markdown(f"""<div class="jala-banner">
<div class="jala-brand-left">{JALA_SVG_LOGO}<div><h1 class="jala-title">{Config.APP_NAME} MONITOR</h1><div class="jala-subtitle">{Config.APP_TAGLINE}</div></div></div>
<div class="jala-banner-right">{conn_badge}<span class="pill-time">🕒 {now_str}</span></div>
</div>""", unsafe_allow_html=True)

    def _render_kpi_cards(self, df: pd.DataFrame):
        latest, prev = df.iloc[-1], df.iloc[-2] if len(df) >= 2 else df.iloc[-1]
        
        # LOGIKA: Jika rewind mode, ambil nilai dari dataframe. Jika live, ambil dari MQTT terbaru (jika ada)
        if st.session_state.rewind_mode or not self.mqtt.last_data:
            curr_ph = float(latest["ph"])
            curr_do = float(latest["do_val"])
            curr_temp = float(latest["temp"])
            curr_tds = float(latest["tds"])
            curr_turb = float(latest["turb"])
        else:
            live_data = self.mqtt.last_data
            curr_ph = float(live_data.get("ph") or latest["ph"])
            curr_do = float(live_data.get("do") or latest["do_val"])
            curr_temp = float(live_data.get("temperature") or latest["temp"])
            curr_tds = float(live_data.get("tds") or latest["tds"])
            curr_turb = float(live_data.get("turbidity") or latest["turb"])

        cols = st.columns(5)
        params = [("ph", curr_ph, prev["ph"]), ("do_val", curr_do, prev["do_val"]), ("temp", curr_temp, prev["temp"]), ("tds", curr_tds, prev["tds"]), ("turb", curr_turb, prev["turb"])]
        for col, (key, curr, prev) in zip(cols, params):
            with col: st.markdown(Renderer.render_kpi_card(key, curr, prev), unsafe_allow_html=True)

    def _render_ai_diagnostic_panel(self, df: pd.DataFrame):
        latest = df.iloc[-1]
        
        # LOGIKA: Sama seperti KPI, jika rewind gunakan data statis
        if st.session_state.rewind_mode or not self.mqtt.last_data:
            curr_ph = float(latest["ph"])
            curr_do = float(latest["do_val"])
            curr_temp = float(latest["temp"])
            curr_tds = float(latest["tds"])
            curr_turb = float(latest["turb"])
            edge_ai_label = str(latest.get("ai_label", "Unknown")).capitalize()
        else:
            live_data = self.mqtt.last_data
            curr_ph = float(live_data.get("ph") or latest["ph"])
            curr_do = float(live_data.get("do") or latest["do_val"])
            curr_temp = float(live_data.get("temperature") or latest["temp"])
            curr_tds = float(live_data.get("tds") or latest["tds"])
            curr_turb = float(live_data.get("turbidity") or latest["turb"])
            edge_ai_label = str(live_data.get("ai_label") or latest.get("ai_label", "Unknown")).capitalize()

        param_statuses, overall_threshold = WaterIntelligenceEngine.get_threshold_status(curr_ph, curr_do, curr_temp, curr_tds, curr_turb)

        if edge_ai_label == "Normal": card_cls, accent = "status-normal", "#06d6a0"
        elif edge_ai_label == "Waspada": card_cls, accent = "status-waspada", "#ffb703"
        else: card_cls, accent = "status-kritis", "#ef476f"

        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
        col_ai, col_thresh = st.columns([1, 1])

        with col_ai:
            st.markdown(f"""<div class="status-card {card_cls}">
<div style="font-size:13px;color:#90e0ef;font-weight:700;text-transform:uppercase;margin-bottom:4px;">Status Edge-AI ESP32</div>
<div style="font-size:24px;font-weight:800;color:{accent};margin-bottom:10px;">{edge_ai_label.upper()}</div>
<div style="font-size:12px;color:#e2e8f0;">Berdasarkan model machine learning yang ditanamkan pada mikrokontroler.</div>
</div>""", unsafe_allow_html=True)

        with col_thresh:
            thresh_color = "#06d6a0" if overall_threshold == "Aman" else "#ef476f"
            status_text = "SEMUA PARAMETER AMAN" if overall_threshold == "Aman" else "ADA PARAMETER TIDAK AMAN"
            masalah = [Config.THRESHOLDS[k]["label"] for k, v in param_statuses.items() if v == "Tidak Aman"]
            ket = f"Parameter di luar batas: <b>{', '.join(masalah)}</b>." if masalah else "Seluruh parameter berada dalam rentang batas aman."

            st.markdown(f"""<div class="status-card" style="background:rgba(255,255,255,0.03); border:1px solid {thresh_color};">
<div style="font-size:13px;color:#90e0ef;font-weight:700;text-transform:uppercase;margin-bottom:4px;">Status Ambang Batas (Threshold)</div>
<div style="font-size:24px;font-weight:800;color:{thresh_color};margin-bottom:10px;">{status_text}</div>
<div style="font-size:12px;color:#e2e8f0;">{ket}</div>
</div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        st.markdown("##### 📋 Rincian Pengecekan Parameter")
        
        values = {"ph": curr_ph, "do_val": curr_do, "temp": curr_temp, "tds": curr_tds, "turb": curr_turb}
        
        grid_html = '<div class="param-grid">'
        for key, stat in param_statuses.items():
            meta = Config.THRESHOLDS[key]
            val = values[key]
            color = "#06d6a0" if stat == "Aman" else "#ef476f"
            icon = "✅ AMAN" if stat == "Aman" else "❌ TIDAK AMAN"
            
            grid_html += f"""<div class="param-box" style="border-color: {color};">
<div class="param-name">{meta['label']}</div>
<div class="param-val">{meta['fmt'].format(val)} <span class="param-unit">{meta['unit']}</span></div>
<div class="param-range">Batas Aman: {meta['min']} - {meta['max']}</div>
<div class="param-status" style="color: {color}; background: {color}22;">{icon}</div>
</div>"""
        
        grid_html += '</div>'
        st.markdown(grid_html, unsafe_allow_html=True)

    def _render_charts(self, df: pd.DataFrame):
        df_plot = df.copy()
        df_plot["time_str"] = pd.to_datetime(df_plot["timestamp"]).dt.strftime("%H:%M:%S")

        c1, c2 = st.columns(2)
        with c1: st.plotly_chart(Renderer.build_trend_chart(df_plot, "time_str", "ph"), use_container_width=True)
        with c2: st.plotly_chart(Renderer.build_trend_chart(df_plot, "time_str", "do_val"), use_container_width=True)

        c3, c4, c5 = st.columns(3)
        with c3: st.plotly_chart(Renderer.build_trend_chart(df_plot, "time_str", "temp"), use_container_width=True)
        with c4: st.plotly_chart(Renderer.build_trend_chart(df_plot, "time_str", "tds"), use_container_width=True)
        with c5: st.plotly_chart(Renderer.build_trend_chart(df_plot, "time_str", "turb"), use_container_width=True)

    def _render_actuator_control(self):
        st.markdown("#### 🎛️ Kontrol Aktuator (MQTT Downlink)")

        live_data = self.mqtt.last_data
        relay1 = live_data.get("relay1", False) if live_data else False
        relay2 = live_data.get("relay2", False) if live_data else False
        pwm_val = live_data.get("pwm", 0) if live_data else 0
        pwm_percent = int((pwm_val / 255) * 100) if pwm_val > 0 else 0

        # --- STATUS PILLS ---
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        c_stat1, c_stat2, c_stat3 = st.columns(3, gap="medium")
        with c_stat1:
            st.markdown(f'<div class="motor-pill-active" style="opacity:{1 if relay1 else 0.4};">DISPENSER PAKAN: {"ON" if relay1 else "OFF"}</div>', unsafe_allow_html=True)
        with c_stat2:
            st.markdown(f'<div class="motor-pill-active" style="opacity:{1 if relay2 else 0.4};">PIRINGAN PAKAN: {"ON" if relay2 else "OFF"}</div>', unsafe_allow_html=True)
        with c_stat3:
            st.markdown(f'<div class="motor-pill-active" style="opacity:{1 if pwm_val > 0 else 0.4};">POMPA PROBIOTIK: {pwm_percent}%</div>', unsafe_allow_html=True)

        st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

        # --- KONTROL BAWAH MENGGUNAKAN CONTAINER BORDER ---
        c1, c2, c3 = st.columns(3, gap="large")
        
        with c1:
            with st.container(border=True):
                st.markdown("##### Dispenser Pakan")
                st.write("") 
                if st.button("🟢 DISPENSER ON", use_container_width=True, key="disp_on"): 
                    self._dispatch_command({"relay1": True}, "Dispenser ON")
                if st.button("🔴 DISPENSER OFF", use_container_width=True, key="disp_off"): 
                    self._dispatch_command({"relay1": False}, "Dispenser OFF")

        with c2:
            with st.container(border=True):
                st.markdown("##### Piringan Pakan")
                st.write("")
                if st.button("🟢 PIRINGAN ON", use_container_width=True, key="pir_on"): 
                    self._dispatch_command({"relay2": True}, "Piringan ON")
                if st.button("🔴 PIRINGAN OFF", use_container_width=True, key="pir_off"): 
                    self._dispatch_command({"relay2": False}, "Piringan OFF")

        with c3:
            with st.container(border=True):
                st.markdown("##### Pompa Probiotik")
                slider_val = st.slider("Kecepatan (%)", min_value=0, max_value=100, value=pwm_percent, step=5, key="slider_pwm_val")
                if st.button("TERAPKAN KECEPATAN", use_container_width=True, type="primary", key="apply_pwm"):
                    pwm_target = int(slider_val * 255 / 100)
                    self._dispatch_command({"pwm": pwm_target}, f"Pompa {slider_val}%")
                    
        with st.expander("📜 Log Perintah"):
            if st.session_state.cmd_log: 
                st.dataframe(pd.DataFrame(st.session_state.cmd_log), use_container_width=True, hide_index=True)
            else: 
                st.info("Belum ada perintah.")

    def _dispatch_command(self, payload: dict, desc: str):
        sent_ok = self.mqtt.send(payload)
        mode = "MQTT (Sukses)" if sent_ok else "MQTT (Gagal/Offline)"
        st.session_state.cmd_log.insert(0, {"Waktu": datetime.now().strftime("%H:%M:%S"), "Perintah": desc, "Jalur": mode})
        st.session_state.cmd_log = st.session_state.cmd_log[:10]
        st.rerun()

    def _render_analytics_and_logs(self, df: pd.DataFrame):
        st.markdown("#### 📋 Riwayat Telemetri Sensor Terbaru")
        display_df = df[["timestamp", "ph", "do_val", "temp", "tds", "turb", "ai_label", "status"]].tail(Config.HISTORY_ROWS).iloc[::-1].reset_index(drop=True)
        display_df.columns = ["Waktu", "pH", "DO (mg/L)", "Suhu (°C)", "TDS / Total Dissolved Solids", "Turbidity (NTU)", "Edge-AI ESP32", "Status Threshold"]
        st.dataframe(display_df, use_container_width=True, hide_index=True, height=400)

    # ==============================================================================
    # LLM INTEGRATION (GROQ) - SINKRON TANPA RERUN DUPLIKASI
    # ==============================================================================
    def _render_ai_assistant(self, df: pd.DataFrame):
        col_title, col_btn = st.columns([4, 1])
        with col_title:
            st.markdown("#### 🤖 Asisten AI JALA")
        with col_btn:
            if st.button("🗑️ Hapus Riwayat Chat", use_container_width=True):
                st.session_state.ai_messages = []
                st.rerun() # Rerun is fine here because we WANT to clear the chat view

        st.caption("Tanyakan apa saja tentang kondisi kolam, rekomendasi pakan, atau tindakan yang perlu diambil berdasarkan data sensor saat ini.")
        
        if not GROQ_AVAILABLE:
            st.error("Library `groq` belum terinstal. Jalankan `pip install groq` di terminal Anda.")
            return

        try:
            api_key = st.secrets["GROQ_API_KEY"]
        except (KeyError, FileNotFoundError):
            st.warning("🔑 **GROQ_API_KEY** tidak ditemukan di `secrets.toml`. Silakan buat file `.streamlit/secrets.toml` dan tambahkan baris:\n\n`GROQ_API_KEY = \"gsk_...\"`")
            return

        # 1. Tampilkan History Chat
        for msg in st.session_state.ai_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # 2. JIKA SEDANG MEMPROSES API CALL
        if st.session_state.ai_processing:
            with st.chat_message("assistant"):
                with st.spinner("JALA AI sedang menganalisis data..."):
                    
                    # Eksekusi API
                    try:
                        client = Groq(api_key=api_key)
                        completion = client.chat.completions.create(
                            model="openai/gpt-oss-120b",
                            messages=st.session_state.pending_payload,
                            temperature=0.5,
                            max_tokens=2048,
                        )
                        response_text = completion.choices[0].message.content
                        st.markdown(response_text)
                        st.session_state.ai_messages.append({"role": "assistant", "content": response_text})
                    
                    except AuthenticationError:
                        st.error("❌ **Autentikasi Gagal:** API Key Groq tidak valid. Periksa kembali `secrets.toml` Anda.")
                    except APIConnectionError:
                        st.error("❌ **Koneksi Gagal:** Tidak dapat terhubung ke server Groq. Periksa koneksi internet Anda.")
                    except RateLimitError:
                        st.error("❌ **Batas Tercapai:** Terlalu banyak permintaan. Silakan tunggu sebentar dan coba lagi.")
                    except Exception as e:
                        st.error(f"❌ **Terjadi Kesalahan:** {e}")
                    finally:
                        # 3. RESET STATE ANTREAN & RERUN UNTUK MENAMPILKAN JAWABAN
                        st.session_state.ai_processing = False
                        st.session_state.pending_payload = None
            st.rerun()
            return 

        # 4. JIKA TIDAK SEDANG MEMPROSES (Tampilkan Input)
        if prompt := st.chat_input("Tanya JALA AI (misal: 'Bagaimana kondisi air sekarang?' atau 'Apakah aman memberi pakan?' )"):
            
            # Simpan pertanyaan ke history UI
            st.session_state.ai_messages.append({"role": "user", "content": prompt})

            # Siapkan Data Sensor & Konteks
            live_data = self.mqtt.last_data
            latest = df.iloc[-1] if not df.empty else {}
            
            # Jika dalam mode rewind, AI menjawab berdasarkan data historis
            if st.session_state.rewind_mode:
                curr_ph = float(latest.get("ph", 0.0))
                curr_do = float(latest.get("do_val", 0.0))
                curr_temp = float(latest.get("temp", 0.0))
                curr_tds = float(latest.get("tds", 0.0))
                curr_turb = float(latest.get("turb", 0.0))
                edge_ai = str(latest.get("ai_label", "Unknown"))
                mode_text = "Data Historis (Rewind)"
            else:
                curr_ph = float(live_data.get("ph") or latest.get("ph", 0.0))
                curr_do = float(live_data.get("do") or latest.get("do_val", 0.0))
                curr_temp = float(live_data.get("temperature") or latest.get("temp", 0.0))
                curr_tds = float(live_data.get("tds") or latest.get("tds", 0.0))
                curr_turb = float(live_data.get("turbidity") or latest.get("turb", 0.0))
                edge_ai = str(live_data.get("ai_label") or latest.get("ai_label", "Unknown"))
                mode_text = "Data Real-Time"
            
            param_statuses, overall = WaterIntelligenceEngine.get_threshold_status(curr_ph, curr_do, curr_temp, curr_tds, curr_turb)
            
            context = f"""
            [MODE: {mode_text}]
            [KONDISI KOLAM]
            - pH Air: {curr_ph:.2f} (Batas: 7.0-9.0) -> {param_statuses['ph']}
            - Dissolved Oxygen (DO): {curr_do:.2f} mg/L (Batas: 4.0-20.0) -> {param_statuses['do_val']}
            - Suhu Air: {curr_temp:.1f} °C (Batas: 26.0-33.0) -> {param_statuses['temp']}
            - TDS: {curr_tds:.0f} ppm (Batas: 10000-35000) -> {param_statuses['tds']}
            - Turbidity: {curr_turb:.1f} NTU (Batas: 6.0-80.0) -> {param_statuses['turb']}
            
            [STATUS KESELURUHAN]
            - Status Ambang Batas (Rule-based): {overall}
            - Prediksi Edge-AI Mikrokontroler: {edge_ai}
            """
            
            system_prompt = (
                "Anda adalah 'JALA AI', asisten ahli akuakultur pintar. "
                "Tugas Anda adalah membantu petambak menganalisis kondisi air kolam mereka. "
                "Gunakan data sensor riil yang diberikan untuk memberikan saran yang praktis, aman, dan mudah dipahami. "
                "Jangan memberikan saran yang berbahaya. Jika parameter berstatus 'Tidak Aman', berikan peringatan tegas dan langkah darurat."
            )

            # Susun Payload
            messages_payload = [{"role": "system", "content": system_prompt}]
            for m in st.session_state.ai_messages[:-1]:
                messages_payload.append(m)
                
            contextualized_prompt = f"Data sensor kolam saya saat ini:\n{context}\n\nPertanyaan saya: {prompt}"
            messages_payload.append({"role": "user", "content": contextualized_prompt})

            # Simpan payload ke antrean state dan set flag pemrosesan
            st.session_state.pending_payload = messages_payload
            st.session_state.ai_processing = True
            st.rerun() # Picu rerun agar masuk ke blok processing di atas

def main():
    JalaDashboard().render()

if __name__ == "__main__":
    main()