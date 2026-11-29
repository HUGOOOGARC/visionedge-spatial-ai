import json
import os
import tempfile
import time
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="VisionEdge Spatial AI · Analítica de Vídeo y Seguridad",
    page_icon="👁️",
    layout="wide",
)

# Evitar que Ultralytics intente escribir configuraciones en rutas protegidas
os.environ["YOLO_CONFIG_DIR"] = tempfile.gettempdir()


@st.cache_resource(show_spinner="🧠 Cargando red neuronal YOLOv8n en memoria...")
def cargar_modelo_yolo():
    return YOLO("yolov8n.pt")


modelo = cargar_modelo_yolo()


# ==============================================================================
# GENERADOR DE ESCENA CCTV DE PRUEBA (PARA DEMO INSTANTÁNEA EN LA NUBE)
# ==============================================================================
def generar_video_demo_cctv(ruta_salida, duracion_seg=8, fps=15):
    ancho, alto = 800, 450
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(ruta_salida, fourcc, fps, (ancho, alto))

    # Agentes simulados con silueta humana realista para que YOLOv8 los detecte y rastree
    agentes = [
        {"x": 80.0, "y": 280.0, "vx": 4.2, "vy": -0.6, "color": (210, 180, 140), "ropa": (40, 90, 180)},
        {"x": 720.0, "y": 240.0, "vx": -3.8, "vy": 0.8, "color": (190, 160, 130), "ropa": (160, 60, 60)},
        {"x": 540.0, "y": 170.0, "vx": 0.4, "vy": 0.3, "color": (200, 170, 145), "ropa": (50, 150, 90)},
        {"x": 160.0, "y": 360.0, "vx": 3.1, "vy": -1.4, "color": (180, 150, 125), "ropa": (120, 120, 40)},
    ]

    total_frames = duracion_seg * fps
    for f in range(total_frames):
        # Fondo estilo pasillo comercial / sala de servidores con perspectiva
        frame = np.full((alto, ancho, 3), (38, 42, 52), dtype=np.uint8)
        # Suelo con cuadrícula de baldosas
        cv2.rectangle(frame, (0, 130), (ancho, alto), (58, 63, 74), -1)
        for gx in range(0, ancho, 80):
            cv2.line(frame, (gx, 130), (int((gx - 400) * 1.6 + 400), alto), (72, 78, 90), 1)
        for gy in range(150, alto, 50):
            cv2.line(frame, (0, gy), (ancho, gy), (72, 78, 90), 1)

        # Estanterías / Racks laterales
        cv2.rectangle(frame, (30, 80), (190, 150), (28, 34, 46), -1)
        cv2.putText(frame, "RACK-A01", (55, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 160, 180), 1)
        cv2.rectangle(frame, (580, 80), (760, 150), (28, 34, 46), -1)
        cv2.putText(frame, "ZONA SERVIDORES", (595, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 160, 180), 1)

        for idx, ag in enumerate(agentes):
            # El agente 2 merodea en la zona superior derecha (ROI)
            if idx == 2:
                ag["x"] = 610 + 35 * np.sin(f * 0.12)
                ag["y"] = 210 + 20 * np.cos(f * 0.10)
            else:
                ag["x"] += ag["vx"]
                ag["y"] += ag["vy"]
                if ag["x"] < 50 or ag["x"] > ancho - 50:
                    ag["vx"] *= -1
                if ag["y"] < 165 or ag["y"] > alto - 30:
                    ag["vy"] *= -1

            cx, cy = int(ag["x"]), int(ag["y"])
            paso = int(6 * np.sin(f * 0.45 + idx))

            # Sombra en el suelo
            cv2.ellipse(frame, (cx, cy), (18, 7), 0, 0, 360, (30, 33, 40), -1)
            # Piernas articuladas
            cv2.line(frame, (cx - 6, cy - 35), (cx - 8 + paso, cy), (30, 35, 55), 6)
            cv2.line(frame, (cx + 6, cy - 35), (cx + 8 - paso, cy), (30, 35, 55), 6)
            # Torso
            cv2.rectangle(frame, (cx - 13, cy - 72), (cx + 13, cy - 34), ag["ropa"], -1)
            # Brazos
            cv2.line(frame, (cx - 14, cy - 68), (cx - 18 - paso // 2, cy - 38), ag["color"], 4)
            cv2.line(frame, (cx + 14, cy - 68), (cx + 18 + paso // 2, cy - 38), ag["color"], 4)
            # Cabeza
            cv2.circle(frame, (cx, cy - 84), 10, ag["color"], -1)

        writer.write(frame)

    writer.release()


# ==============================================================================
# MOTOR DE ÁLGEBRA VECTORIAL Y PROCESAMIENTO ESPACIO-TEMPORAL
# ==============================================================================
def lado_linea(px, py, x1, y1, x2, y2):
    return (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)


def procesar_stream_video(
    ruta_video,
    confianza_min,
    linea_y_pct,
    roi_cfg,
    umbral_merodeo_seg,
    mostrar_heatmap,
    mostrar_trails,
    max_frames=180,
):
    cap = cv2.VideoCapture(ruta_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Redimensionar si es 4K/1080p para mantener alta velocidad en CPU
    escala = min(1.0, 800.0 / max(ancho, 1))
    w_proc = int(ancho * escala)
    h_proc = int(alto * escala)

    # Coordenadas de la línea virtual de conteo
    ly = int(h_proc * (linea_y_pct / 100.0))
    lx1, lx2 = int(w_proc * 0.08), int(w_proc * 0.92)

    # Coordenadas del Polígono ROI (Zona Restringida / Escaparate)
    rx1 = int(w_proc * (roi_cfg["x1"] / 100.0))
    ry1 = int(h_proc * (roi_cfg["y1"] / 100.0))
    rx2 = int(w_proc * (roi_cfg["x2"] / 100.0))
    ry2 = int(h_proc * (roi_cfg["y2"] / 100.0))

    # Estructuras de estado del Tracking
    historial_pos = defaultdict(list)
    lado_anterior = {}
    ids_contados_entrada = set()
    ids_contados_salida = set()
    tiempo_en_roi = defaultdict(float)
    alertas_emitidas = set()

    entradas = 0
    salidas = 0
    mapa_calor = np.zeros((h_proc, w_proc), dtype=np.float32)

    serie_temporal = []
    eventos_forenses = []
    frames_renderizados = []

    # Reiniciar el tracker interno de Ultralytics para una sesión limpia
    if hasattr(modelo, "predictor") and modelo.predictor is not None:
        modelo.predictor = None

    barra_progreso = st.progress(0, text="Analizando fotogramas con YOLOv8 + ByteTrack...")
    visor_vivo = st.empty()

    frame_idx = 0
    total_estimado = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames, max_frames)

    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if escala != 1.0:
            frame = cv2.resize(frame, (w_proc, h_proc))

        tiempo_actual_seg = round(frame_idx / fps, 2)

        # Ejecutar YOLOv8 + ByteTrack filtrando únicamente clase 0 (Personas)
        resultados = modelo.track(
            frame,
            persist=True,
            classes=[0],
            conf=confianza_min,
            tracker="bytetrack.yaml",
            verbose=False,
        )

        aforo_frame = 0
        ocupacion_roi_frame = 0

        # Dibujar Zona ROI (Polígono de interés)
        overlay_roi = frame.copy()
        cv2.rectangle(overlay_roi, (rx1, ry1), (rx2, ry2), (180, 70, 220), -1)
        cv2.addWeighted(overlay_roi, 0.18, frame, 0.82, 0, frame)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (229, 93, 155), 2)
        cv2.putText(
            frame,
            "ZONA ROI / CONTROL",
            (rx1 + 6, ry1 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (240, 180, 255),
            1,
        )

        # Dibujar Línea Virtual de Conteo
        cv2.line(frame, (lx1, ly), (lx2, ly), (212, 245, 0), 2)
        cv2.putText(
            frame,
            "LINEA CONTEO (IN / OUT)",
            (lx1, ly - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (212, 245, 0),
            1,
        )

        boxes = resultados[0].boxes
        if boxes is not None and len(boxes) > 0:
            coords = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            ids = (
                boxes.id.int().cpu().tolist()
                if boxes.id is not None
                else list(range(1, len(coords) + 1))
            )

            for box, conf, track_id in zip(coords, confs, ids):
                x1, y1, x2, y2 = map(int, box)
                # Punto de anclaje en los pies (proyección espacial en el plano del suelo)
                foot_x = int((x1 + x2) / 2)
                foot_y = int(y2)

                aforo_frame += 1
                historial_pos[track_id].append((foot_x, foot_y))
                if len(historial_pos[track_id]) > 25:
                    historial_pos[track_id].pop(0)

                # Acumular densidad térmica en el mapa de calor
                cv2.circle(mapa_calor, (foot_x, foot_y), 22, 1.0, -1)

                # 1. Comprobar cruce de línea virtual (Álgebra Vectorial)
                lado_actual = lado_linea(foot_x, foot_y, lx1, ly, lx2, ly)
                if track_id in lado_anterior:
                    if lado_anterior[track_id] < 0 and lado_actual >= 0:
                        if track_id not in ids_contados_entrada:
                            entradas += 1
                            ids_contados_entrada.add(track_id)
                            eventos_forenses.append(
                                {
                                    "Tiempo (s)": tiempo_actual_seg,
                                    "ID Sujeto": f"ID-{track_id:02d}",
                                    "Evento": "ENTRADA (Cruce IN)",
                                    "Severidad": "Informativo",
                                    "Detalle": f"Cruce detectado en coordenada ({foot_x}, {foot_y})",
                                }
                            )
                    elif lado_anterior[track_id] > 0 and lado_actual <= 0:
                        if track_id not in ids_contados_salida:
                            salidas += 1
                            ids_contados_salida.add(track_id)
                            eventos_forenses.append(
                                {
                                    "Tiempo (s)": tiempo_actual_seg,
                                    "ID Sujeto": f"ID-{track_id:02d}",
                                    "Evento": "SALIDA (Cruce OUT)",
                                    "Severidad": "Informativo",
                                    "Detalle": f"Salida detectada en coordenada ({foot_x}, {foot_y})",
                                }
                            )
                lado_anterior[track_id] = lado_actual

                # 2. Comprobar permanencia dentro de Zona ROI (Dwell Time / Loitering)
                dentro_roi = (rx1 <= foot_x <= rx2) and (ry1 <= foot_y <= ry2)
                color_caja = (212, 245, 0)  # Cian por defecto

                if dentro_roi:
                    ocupacion_roi_frame += 1
                    tiempo_en_roi[track_id] += 1.0 / fps
                    color_caja = (0, 183, 255)  # Ámbar dentro de zona

                    if tiempo_en_roi[track_id] >= umbral_merodeo_seg:
                        color_caja = (75, 75, 255)  # Rojo alerta merodeo
                        if track_id not in alertas_emitidas:
                            alertas_emitidas.add(track_id)
                            eventos_forenses.append(
                                {
                                    "Tiempo (s)": tiempo_actual_seg,
                                    "ID Sujeto": f"ID-{track_id:02d}",
                                    "Evento": "ALERTA MERODEO / INTRUSIÓN ROI",
                                    "Severidad": "Crítico",
                                    "Detalle": f"Permanencia > {umbral_merodeo_seg}s en zona controlada",
                                }
                            )

                # Dibujar estela de trayectoria (Trail)
                if mostrar_trails and len(historial_pos[track_id]) > 1:
                    pts = np.array(historial_pos[track_id], dtype=np.int32)
                    cv2.polylines(frame, [pts], False, color_caja, 2)

                # Dibujar caja delimitadora y etiqueta de telemetría
                cv2.rectangle(frame, (x1, y1), (x2, y2), color_caja, 2)
                cv2.circle(frame, (foot_x, foot_y), 4, (255, 255, 255), -1)

                etiqueta = f"ID-{track_id:02d} ({int(conf * 100)}%)"
                if tiempo_en_roi[track_id] > 0:
                    etiqueta += f" | ROI: {tiempo_en_roi[track_id]:.1f}s"

                cv2.rectangle(frame, (x1, y1 - 20), (x1 + len(etiqueta) * 8, y1), color_caja, -1)
                cv2.putText(
                    frame,
                    etiqueta,
                    (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (11, 15, 25),
                    1,
                )

        # Superponer Mapa de Calor Gaussiano en tiempo real
        if mostrar_heatmap and np.max(mapa_calor) > 0:
            calor_blur = cv2.GaussianBlur(mapa_calor, (31, 31), 0)
            calor_norm = cv2.normalize(calor_blur, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            calor_color = cv2.applyColorMap(calor_norm, cv2.COLORMAP_JET)
            mascara = calor_norm > 15
            frame[mascara] = cv2.addWeighted(frame, 0.55, calor_color, 0.45, 0)[mascara]

        # HUD superior de telemetría sobre el vídeo
        cv2.rectangle(frame, (10, 10), (430, 42), (11, 15, 25), -1)
        cv2.putText(
            frame,
            f"AFORO: {aforo_frame} | IN: {entradas} | OUT: {salidas} | ROI: {ocupacion_roi_frame}",
            (18, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (212, 245, 0),
            2,
        )

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if frame_idx % 2 == 0:
            visor_vivo.image(
                frame_rgb,
                caption=f"Stream Procesado en Vivo · Fotograma {frame_idx + 1} ({tiempo_actual_seg}s)",
                use_container_width=True,
            )

        if frame_idx % 5 == 0:
            frames_renderizados.append((tiempo_actual_seg, frame_rgb))

        serie_temporal.append(
            {
                "Tiempo (s)": tiempo_actual_seg,
                "Aforo Total": aforo_frame,
                "Ocupación Zona ROI": ocupacion_roi_frame,
                "Entradas Acumuladas": entradas,
                "Salidas Acumuladas": salidas,
            }
        )

        frame_idx += 1
        barra_progreso.progress(min(frame_idx / total_estimado, 1.0))

    cap.release()
    barra_progreso.empty()

    # Generar imagen final consolidada del Mapa de Calor
    heatmap_final_rgb = None
    if frames_renderizados and np.max(mapa_calor) > 0:
        base_img = cv2.cvtColor(frames_renderizados[-1][1], cv2.COLOR_RGB2BGR)
        calor_blur = cv2.GaussianBlur(mapa_calor, (41, 41), 0)
        calor_norm = cv2.normalize(calor_blur, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        calor_color = cv2.applyColorMap(calor_norm, cv2.COLORMAP_JET)
        combinada = cv2.addWeighted(base_img, 0.45, calor_color, 0.55, 0)
        heatmap_final_rgb = cv2.cvtColor(combinada, cv2.COLOR_BGR2RGB)

    return {
        "entradas": entradas,
        "salidas": salidas,
        "ids_unicos": len(historial_pos),
        "alertas_roi": len(alertas_emitidas),
        "tiempo_en_roi": dict(tiempo_en_roi),
        "serie_temporal": pd.DataFrame(serie_temporal),
        "eventos_forenses": pd.DataFrame(eventos_forenses),
        "heatmap_final": heatmap_final_rgb,
        "frames_muestra": frames_renderizados,
    }


# ==============================================================================
# INTERFAZ SAAS (BARRA LATERAL + PANELES EJECUTIVOS)
# ==============================================================================
with st.sidebar:
    st.title("👁️ VisionEdge AI")
    st.caption("Spatial Analytics & Perimeter Security")
    st.divider()

    st.subheader("🧠 Motor Neuronal")
    conf_yolo = st.slider("Umbral de confianza YOLOv8:", 0.15, 0.85, 0.35, 0.05)
    max_fotogramas = st.slider("Límite de fotogramas a auditar:", 60, 300, 140, 20)

    st.subheader("📐 Geocercas y Reglas ROI")
    linea_y = st.slider("Posición vertical línea conteo (%):", 20, 85, 58)
    umbral_loitering = st.slider("Alerta permanencia en ROI (seg):", 1.0, 10.0, 2.5, 0.5)

    with st.expander("Coordenadas Zona ROI (%)"):
        rx1_p = st.slider("ROI Izquierda (X1)", 0, 80, 55)
        ry1_p = st.slider("ROI Superior (Y1)", 0, 80, 22)
        rx2_p = st.slider("ROI Derecha (X2)", 20, 100, 96)
        ry2_p = st.slider("ROI Inferior (Y2)", 20, 100, 62)

    st.subheader("🎨 Capas Visuales")
    ver_heatmap = st.toggle("Mapa de Calor en Vivo (Heatmap)", value=True)
    ver_trails = st.toggle("Estelas de Trayectoria (ByteTrack)", value=True)

st.title("👁️ VisionEdge Spatial AI · Analítica de Vídeo y Seguridad")
st.caption(
    "Detección Neuronal (YOLOv8) · Tracking Multi-Objeto (ByteTrack) · Conteo Vectorial y Mapas de Calor"
)

tab_stream, tab_bi, tab_audit = st.tabs(
    [
        "🎥 Monitor de Inferencia en Vivo",
        "📊 Inteligencia de Negocio y Heatmaps",
        "📋 Registro Forense y Exportación API",
    ]
)

with tab_stream:
    modo_fuente = st.radio(
        "Selecciona la fuente de vídeo:",
        [
            "🚀 Escena Demo CCTV Integrada (Prueba Instantánea)",
            "📁 Subir Vídeo Real de Cámara (.mp4, .avi, .mov)",
            "📸 Captura Instantánea desde Webcam",
        ],
        horizontal=True,
    )

    ruta_temporal = None

    if modo_fuente.startswith("🚀"):
        st.info(
            "El simulador renderiza un entorno de videovigilancia con múltiples sujetos desplazándose, "
            "cruzando la línea virtual y merodeando frente a la zona de servidores para poner a prueba YOLOv8 + ByteTrack."
        )
        if st.button("▶️ Iniciar Análisis Espacial en Vivo", type="primary"):
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            generar_video_demo_cctv(tmp.name, duracion_seg=9, fps=15)
            ruta_temporal = tmp.name

    elif modo_fuente.startswith("📁"):
        video_subido = st.file_uploader(
            "Carga una grabación de seguridad o tránsito peatonal:",
            type=["mp4", "avi", "mov", "mkv"],
        )
        if video_subido is not None and st.button("▶️ Procesar Vídeo Subido", type="primary"):
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tmp.write(video_subido.read())
            ruta_temporal = tmp.name

    else:
        foto_cam = st.camera_input("Toma una captura con tu cámara para auditar detección y ROI:")
        if foto_cam is not None:
            bytes_img = np.asarray(bytearray(foto_cam.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(bytes_img, cv2.IMREAD_COLOR)
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            h, w, _ = img_bgr.shape
            writer = cv2.VideoWriter(tmp.name, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
            for _ in range(15):
                writer.write(img_bgr)
            writer.release()
            ruta_temporal = tmp.name

    if ruta_temporal is not None:
        roi_config = {"x1": rx1_p, "y1": ry1_p, "x2": rx2_p, "y2": ry2_p}
        resultados_analisis = procesar_stream_video(
            ruta_video=ruta_temporal,
            confianza_min=conf_yolo,
            linea_y_pct=linea_y,
            roi_cfg=roi_config,
            umbral_merodeo_seg=umbral_loitering,
            mostrar_heatmap=ver_heatmap,
            mostrar_trails=ver_trails,
            max_frames=max_fotogramas,
        )
        st.session_state.vision_resultados = resultados_analisis
        st.success("✅ Procesamiento completado. Revisa los mapas de calor y eventos en las pestañas superiores.")

res = st.session_state.get("vision_resultados")

with tab_bi:
    if res is None:
        st.info("Ejecuta primero un análisis de vídeo en la pestaña **🎥 Monitor de Inferencia en Vivo**.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sujetos Únicos (ByteTrack)", res["ids_unicos"])
        m2.metric("Cruces Entrada (IN)", res["entradas"])
        m3.metric("Cruces Salida (OUT)", res["salidas"])
        m4.metric("Alertas Merodeo ROI", res["alertas_roi"])

        c_b1, c_b2 = st.columns([1.15, 1])
        with c_b1:
            st.subheader("📈 Evolución Temporal de Aforo y Zona ROI")
            df_ts = res["serie_temporal"]
            if not df_ts.empty:
                fig_ts = px.line(
                    df_ts,
                    x="Tiempo (s)",
                    y=["Aforo Total", "Ocupación Zona ROI"],
                    markers=True,
                    title="Ocupación en Tiempo Real por Segundo",
                )
                fig_ts.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
                )
                st.plotly_chart(fig_ts, use_container_width=True)

        with c_b2:
            st.subheader("🔥 Mapa de Calor Consolidado (Puntos Calientes)")
            if res["heatmap_final"] is not None:
                st.image(
                    res["heatmap_final"],
                    caption="Densidad acumulada de tránsito sobre el plano de cámara",
                    use_container_width=True,
                )

        if res["tiempo_en_roi"]:
            st.subheader("⏱️ Tiempo de Permanencia (Dwell Time) por ID en Zona ROI")
            df_dwell = pd.DataFrame(
                [
                    {"ID Sujeto": f"ID-{k:02d}", "Permanencia ROI (s)": round(v, 2)}
                    for k, v in res["tiempo_en_roi"].items()
                ]
            ).sort_values("Permanencia ROI (s)", ascending=False)
            fig_dwell = px.bar(
                df_dwell,
                x="ID Sujeto",
                y="Permanencia ROI (s)",
                color="Permanencia ROI (s)",
                color_continuous_scale=["#00F5D4", "#FFB703", "#FF4B4B"],
                title="Ranking de Permanencia en Zona Controlada",
            )
            fig_dwell.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_dwell, use_container_width=True)

with tab_audit:
    if res is None:
        st.info("Ejecuta primero un análisis de vídeo para generar el registro forense de eventos.")
    else:
        st.subheader("📋 Log Forense de Eventos Espaciales")
        df_ev = res["eventos_forenses"]
        if df_ev.empty:
            st.write("No se registraron cruces de línea ni alertas de permanencia en este fragmento.")
        else:
            st.dataframe(df_ev, use_container_width=True)

            col_d1, col_d2 = st.columns(2)
            with col_d1:
                st.download_button(
                    label="⬇️ Descargar Auditoría Forense (.csv)",
                    data=df_ev.to_csv(index=False).encode("utf-8"),
                    file_name="visionedge_auditoria_eventos.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with col_d2:
                payload_api = {
                    "plataforma": "VisionEdge Spatial AI",
                    "resumen_kpis": {
                        "sujetos_unicos": res["ids_unicos"],
                        "entradas": res["entradas"],
                        "salidas": res["salidas"],
                        "alertas_roi": res["alertas_roi"],
                    },
                    "eventos": df_ev.to_dict(orient="records"),
                }
                st.download_button(
                    label="⬇️ Exportar Payload Webhook / API (.json)",
                    data=json.dumps(payload_api, indent=2, ensure_ascii=False).encode("utf-8"),
                    file_name="visionedge_webhook_payload.json",
                    mime="application/json",
                    use_container_width=True,
                )
