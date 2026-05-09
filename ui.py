import sys
import os
import threading
import queue
import sounddevice as sd
import numpy as np
import torch
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QPushButton, QLabel, QTextEdit, QFileDialog
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from model import ASRModel


class SpeechRecognizerUI(QWidget):
    # result, is_final, in_session（True 表示实时会话中的短句，结果应追加到当前会话并且暂不写入历史）
    result_ready = pyqtSignal(str, bool, bool)
    error_ready = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle('语音识别系统')
        self.setGeometry(300, 200, 600, 400)
        self.asr = ASRModel()
        self.model_loaded = False
        self.audio_queue = queue.Queue()
        self.recording = False
        self.realtime_active = False
        self.current_mode = 'idle'  # 'idle'|'record'|'realtime'
        self._session_has_content = False  # 标记当前 result_text 是否为会话期未归档内容
        self.init_ui()
        # 用于合并中间识别结果（只在更长或最终结果时更新显示）
        self._last_displayed_result = ''
        self.result_ready.connect(self._on_result_ready)
        self.error_ready.connect(self._on_error_ready)

    def create_white_icon(self, icon_path, size=20):
        """将图标转换为白色，用于红色按钮背景"""
        from PyQt6.QtGui import QPixmap, QIcon, QPainter, QColor
        pix = QPixmap(icon_path)
        if pix.isNull():
            return None
        # 创建白色版本的图标
        white_pix = QPixmap(pix.size())
        white_pix.fill(Qt.GlobalColor.transparent)
        painter = QPainter(white_pix)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.drawPixmap(0, 0, pix)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        # 使用白色
        painter.fillRect(white_pix.rect(), QColor(255, 255, 255))
        painter.end()
        return QIcon(white_pix.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
    
    def init_ui(self):
        from PyQt6.QtGui import QPixmap, QIcon
        from PyQt6.QtWidgets import QHBoxLayout, QFrame, QSplitter

        # 窗口基础设置（参考 voice_ui 风格）
        self.setMinimumSize(900, 700)
        self.resize(900, 700)
        
        # 设置窗口背景色（如果没有背景图片）
        self.setStyleSheet('''
            QWidget {
                background-color: #f5f5f5;
            }
        ''')

        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(16)

        # 顶部条（图标 + 标题 + 夜间模式） —— 白底圆角风格，带阴影效果
        top_bar = QFrame()
        top_bar_layout = QHBoxLayout(top_bar)
        top_bar_layout.setContentsMargins(16, 10, 16, 10)
        top_bar.setStyleSheet('''
            QFrame {
                background-color: #ffffff; 
                border-radius: 10px;
                border: 1px solid #e8e8e8;
            }
        ''')
        top_bar.setFixedHeight(84)

        # 标题图标 - 使用emoji，更美观且对齐
        title_icon = QLabel('🎙️')
        title_icon.setFixedSize(56, 56)
        title_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_icon.setStyleSheet('''
            QLabel {
                font-size: 40px;
                background-color: #f8f8f8;
                border-radius: 28px;
                border: 2px solid #e8e8e8;
            }
        ''')

        title_label = QLabel('智能语音识别系统')
        title_label.setObjectName('TitleLabel')
        title_label.setFont(QFont('微软雅黑', 28, QFont.Weight.Bold))
        title_label.setStyleSheet('color: #222222; background: transparent; border: none;')

        top_bar_layout.addWidget(title_icon, alignment=Qt.AlignmentFlag.AlignVCenter)
        top_bar_layout.addWidget(title_label, alignment=Qt.AlignmentFlag.AlignVCenter)
        top_bar_layout.addStretch(1)
        
        # 夜间模式切换按钮（小深色圆角按钮，带悬停效果和图标）
        self.night_btn = QPushButton('🌙 夜间模式')
        self.night_btn.setCheckable(True)
        self.night_btn.setFixedSize(130, 40)
        self.night_btn.setStyleSheet('''
            QPushButton {
                background: #444444; 
                color: white; 
                border-radius: 8px;
                font-size: 14px;
                font-weight: 500;
                border: none;
            }
            QPushButton:hover {
                background: #555555;
            }
            QPushButton:pressed {
                background: #333333;
            }
            QPushButton:checked {
                background: #666666;
            }
        ''')
        self.night_btn.clicked.connect(self.toggle_night_mode)
        top_bar_layout.addWidget(self.night_btn)

        main_layout.addWidget(top_bar)

        # 功能按钮区（两组风格），使用白色圆角容器，红色主按钮，带阴影效果
        func_frame = QFrame()
        func_layout = QHBoxLayout(func_frame)
        func_layout.setContentsMargins(16, 12, 16, 12)
        func_layout.setSpacing(24)
        func_frame.setStyleSheet('''
            QFrame {
                background-color: #ffffff; 
                border-radius: 10px;
                border: 1px solid #e8e8e8;
            }
        ''')

        # 模型按钮 - 使用白色图标
        self.load_btn = QPushButton('加载识别模型')
        self.load_btn.setFixedSize(160, 48)
        _icon_path = os.path.join('icons', 'model.png')
        white_icon = self.create_white_icon(_icon_path, 20)
        if white_icon:
            self.load_btn.setIcon(white_icon)
            self.load_btn.setIconSize(QPixmap(_icon_path).scaled(20, 20, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation).size())
        self.load_btn.clicked.connect(self.load_model)

        # 语音控制按钮（创建并连接），并添加白色图标
        self.record_btn = QPushButton('开始录音识别')
        self.record_btn.setFixedSize(160, 48)
        _icon_path = os.path.join('icons', 'mic.png')
        white_icon = self.create_white_icon(_icon_path, 20)
        if white_icon:
            self.record_btn.setIcon(white_icon)
            self.record_btn.setIconSize(QPixmap(_icon_path).scaled(20, 20, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation).size())
        self.record_btn.clicked.connect(self.start_recording)

        self.stop_btn = QPushButton('停止录音')
        self.stop_btn.setFixedSize(160, 48)
        _icon_path = os.path.join('icons', 'stop.png')
        white_icon = self.create_white_icon(_icon_path, 20)
        if white_icon:
            self.stop_btn.setIcon(white_icon)
            self.stop_btn.setIconSize(QPixmap(_icon_path).scaled(20, 20, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation).size())
        self.stop_btn.clicked.connect(self.stop_recording)

        self.upload_btn = QPushButton('上传音频文件识别')
        self.upload_btn.setFixedSize(210, 48)
        _icon_path = os.path.join('icons', 'upload.png')
        white_icon = self.create_white_icon(_icon_path, 20)
        if white_icon:
            self.upload_btn.setIcon(white_icon)
            self.upload_btn.setIconSize(QPixmap(_icon_path).scaled(20, 20, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation).size())
        else:
            # 如果没有upload.png，尝试使用file.png
            _icon_path = os.path.join('icons', 'file.png')
            white_icon = self.create_white_icon(_icon_path, 20)
            if white_icon:
                self.upload_btn.setIcon(white_icon)
                self.upload_btn.setIconSize(QPixmap(_icon_path).scaled(20, 20, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation).size())
        self.upload_btn.clicked.connect(self.upload_audio)

        self.realtime_btn = QPushButton('实时语音识别')
        self.realtime_btn.setFixedSize(160, 48)
        # 如果没有realtime.png，使用mic.png作为替代
        _icon_path = os.path.join('icons', 'realtime.png')
        if not os.path.exists(_icon_path):
            _icon_path = os.path.join('icons', 'mic.png')
        white_icon = self.create_white_icon(_icon_path, 20)
        if white_icon:
            self.realtime_btn.setIcon(white_icon)
            self.realtime_btn.setIconSize(QPixmap(_icon_path).scaled(20, 20, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation).size())
        self.realtime_btn.clicked.connect(self.start_realtime)

        # 统一按钮样式（红色主按钮，带悬停效果，文字和图标居中对齐）
        btn_style = '''
            QPushButton {
                background-color: #d92121; 
                color: white; 
                border-radius: 8px; 
                font-size: 15px; 
                padding: 10px 8px; 
                margin: 0 12px; 
                border: none;
                font-weight: 500;
                text-align: center;
            }
            QPushButton:hover {
                background-color: #c01d1d;
            }
            QPushButton:pressed {
                background-color: #a81919;
            }
        '''
        disabled_style = '''
            QPushButton {
                background-color: #dddddd; 
                color: #888888; 
                border-radius: 8px; 
                margin: 0 8px; 
                border: none;
                font-size: 15px;
                padding: 10px 12px;
                text-align: center;
            }
        '''
        for b in (self.load_btn, self.record_btn, self.stop_btn, self.upload_btn, self.realtime_btn):
            b.setStyleSheet(btn_style)

        func_layout.addWidget(self.load_btn)
        func_layout.addStretch(1)
        func_layout.addWidget(self.record_btn)
        func_layout.addWidget(self.stop_btn)
        func_layout.addWidget(self.upload_btn)
        # 在上传按钮与实时按钮之间添加固定间距，防止视觉连在一起
        func_layout.addSpacing(36)
        func_layout.addWidget(self.realtime_btn)
        func_layout.addStretch(1)

        main_layout.addWidget(func_frame)

        # 内容分割：上 半 为 当前识别结果，下 半 为 历史记录
        content_splitter = QSplitter(Qt.Orientation.Vertical)

        # 识别结果面板（带导出按钮），美化样式
        result_panel = QFrame()
        result_layout = QVBoxLayout(result_panel)
        result_layout.setContentsMargins(16, 12, 16, 12)
        result_layout.setSpacing(8)
        result_panel.setStyleSheet('''
            QFrame {
                background-color: #ffffff; 
                border-radius: 10px;
                border: 1px solid #e8e8e8;
            }
        ''')

        result_header = QHBoxLayout()
        # 标题 - 移除图标，移除背景框
        result_title = QLabel('当前识别结果')
        result_title.setFont(QFont('微软雅黑', 16, QFont.Weight.Bold))
        result_title.setStyleSheet('color: #d92121; padding: 4px 0px; background: transparent; border: none;')
        
        result_header.addWidget(result_title)
        result_header.addStretch(1)

        # 导出当前识别结果按钮（保留功能，美化样式）
        self.export_result_btn = QPushButton('导出识别结果')
        self.export_result_btn.setFixedSize(140, 34)
        _icon_path = os.path.join('icons', 'file.png')
        _pix = QPixmap(_icon_path)
        if not _pix.isNull():
            self.export_result_btn.setIcon(QIcon(_pix))
            self.export_result_btn.setIconSize(_pix.scaled(16, 16, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation).size())
        self.export_result_btn.setStyleSheet('''
            QPushButton {
                background-color: #f5f5f5; 
                color: #333333; 
                border-radius: 6px;
                font-size: 13px;
                border: 1px solid #d0d0d0;
            }
            QPushButton:hover {
                background-color: #e8e8e8;
                border: 1px solid #c0c0c0;
            }
            QPushButton:pressed {
                background-color: #d8d8d8;
            }
        ''')
        self.export_result_btn.clicked.connect(self.export_result)
        result_header.addWidget(self.export_result_btn)

        result_layout.addLayout(result_header)

        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText('🎯 识别结果将显示在这里...')
        self.result_text.setFont(QFont('微软雅黑', 14))
        self.result_text.setStyleSheet('''
            QTextEdit {
                background-color: #fafafa;
                border: 1px solid #e0e0e0;
                border-radius: 8px;
                padding: 12px;
                color: #333333;
                line-height: 1.6;
            }
            QTextEdit:focus {
                border: 1px solid #d92121;
            }
        ''')
        result_layout.addWidget(self.result_text)

        content_splitter.addWidget(result_panel)

        # 历史记录面板（保留导出历史按钮），美化样式
        history_panel = QFrame()
        history_layout = QVBoxLayout(history_panel)
        history_layout.setContentsMargins(16, 12, 16, 12)
        history_layout.setSpacing(8)
        history_panel.setStyleSheet('''
            QFrame {
                background-color: #ffffff; 
                border-radius: 10px;
                border: 1px solid #e8e8e8;
            }
        ''')

        # 历史记录标题 - 移除图标，移除背景框
        history_title = QLabel('历史识别记录')
        history_title.setFont(QFont('微软雅黑', 16, QFont.Weight.Bold))
        history_title.setStyleSheet('color: #d92121; padding: 4px 0px; background: transparent; border: none;')
        history_layout.addWidget(history_title)

        self.history_text = QTextEdit()
        self.history_text.setReadOnly(True)
        self.history_text.setPlaceholderText('📜 历史识别记录将显示在这里...')
        self.history_text.setFont(QFont('微软雅黑', 13))
        self.history_text.setStyleSheet('''
            QTextEdit {
                background-color: #fafafa;
                border: 1px solid #e0e0e0;
                border-radius: 8px;
                padding: 12px;
                color: #333333;
                line-height: 1.6;
            }
            QTextEdit:focus {
                border: 1px solid #d92121;
            }
        ''')
        history_layout.addWidget(self.history_text)

        # 历史导出按钮，美化样式
        tail_h = QHBoxLayout()
        tail_h.addStretch(1)
        export_hist_btn = QPushButton('导出历史')
        export_hist_btn.setFixedSize(120, 34)
        _icon_path = os.path.join('icons', 'file.png')
        _pix = QPixmap(_icon_path)
        if not _pix.isNull():
            export_hist_btn.setIcon(QIcon(_pix))
            export_hist_btn.setIconSize(_pix.scaled(16, 16, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation).size())
        export_hist_btn.setStyleSheet('''
            QPushButton {
                background-color: #f5f5f5; 
                color: #333333; 
                border-radius: 6px;
                font-size: 13px;
                border: 1px solid #d0d0d0;
            }
            QPushButton:hover {
                background-color: #e8e8e8;
                border: 1px solid #c0c0c0;
            }
            QPushButton:pressed {
                background-color: #d8d8d8;
            }
        ''')
        export_hist_btn.clicked.connect(self.export_history)
        tail_h.addWidget(export_hist_btn)
        history_layout.addLayout(tail_h)

        content_splitter.addWidget(history_panel)

        # 添加分割器到主布局
        content_splitter.setSizes([300, 400])
        main_layout.addWidget(content_splitter)

        self.setLayout(main_layout)
        
        # 初始化停止按钮状态：初始为可用（红色）
        self.update_stop_button_state()

    def update_stop_button_state(self):
        """更新停止按钮的状态和样式"""
        disabled_style = '''
            QPushButton {
                background-color: #dddddd; 
                color: #888888; 
                border-radius: 8px; 
                margin: 0 8px; 
                border: none;
                font-size: 15px;
                padding: 8px 16px;
            }
        '''
        btn_style = '''
            QPushButton {
                background-color: #d92121; 
                color: white; 
                border-radius: 8px; 
                font-size: 15px; 
                padding: 8px 16px; 
                margin: 0 8px; 
                border: none;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #c01d1d;
            }
            QPushButton:pressed {
                background-color: #a81919;
            }
        '''
        # 如果正在录音或实时识别，停止按钮应该可用（红色）
        if self.recording or self.realtime_active:
            self.stop_btn.setEnabled(True)
            self.stop_btn.setStyleSheet(btn_style)
        else:
            # 初始状态：红色（可用），但点击时检查是否有功能在运行
            # 停止后：灰色（禁用）
            # 这里我们根据是否有活动功能来决定状态
            # 初始状态应该是红色可用，但实际逻辑在stop_recording中处理
            self.stop_btn.setEnabled(True)
            self.stop_btn.setStyleSheet(btn_style)

    def set_style_sheet(self, mode='normal'):
        """统一设置样式：mode 可选 'normal' 或 'night'"""
        if mode == 'night':
            style = """
                QWidget { 
                    background-color: #2c2c2c;
                }
                QPushButton { background-color: #444444; color: #e0e6f0; border-radius: 8px; padding: 6px 12px; font-size: 14px; }
                QPushButton:disabled { background-color: #666666; color: #888; }
                QLabel#TitleLabel { color: #e0e6f0; font-size: 20px; font-weight: bold; background: transparent; border: none; }
                QLabel { font-size: 15px; color: #e0e6f0; background-color: #333333; padding: 5px; border-radius: 5px; }
                QTextEdit { background: #333333; border-radius: 8px; font-size: 14px; padding: 8px; border: 1px solid #444a58; color: #e0e6f0; }
                QFrame { background-color: #333333; border-radius: 10px; }
            """
        else:
            style = """
                QWidget { 
                    background-color: #f5f5f5;
                }
                QPushButton { background-color: #d92121; color: white; border-radius: 8px; padding: 6px 12px; font-size: 14px; }
                QPushButton:disabled { background-color: #dddddd; color: #666666; }
                QLabel#TitleLabel { color: #333333; font-size: 20px; font-weight: bold; background: transparent; border: none; }
                QLabel { font-size: 15px; color: #333333; background-color: #ffffff; padding: 5px; border-radius: 5px; }
                QTextEdit { background: #ffffff; border-radius: 8px; font-size: 14px; padding: 8px; border: 1px solid #e1e1e1; }
                QFrame { background-color: #ffffff; border-radius: 10px; }
            """
        self.setStyleSheet(style)


    def toggle_night_mode(self):
        if self.night_btn.isChecked():
            self.set_style_sheet('night')
            self.night_btn.setText('☀️ 日间模式')
        else:
            self.set_style_sheet('normal')
            self.night_btn.setText('🌙 夜间模式')

    def export_result(self):
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        text = self.result_text.toPlainText()
        if not text.strip():
            QMessageBox.information(self, '提示', '没有可导出的识别结果！')
            return
        file_path, _ = QFileDialog.getSaveFileName(self, '导出识别结果', 'result.txt', 'Text Files (*.txt)')
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(text)
                QMessageBox.information(self, '导出成功', f'识别结果已保存到：\n{file_path}')
            except Exception as e:
                QMessageBox.warning(self, '导出失败', f'保存文件时出错：{str(e)}')

    def export_history(self):
        from PyQt6.QtWidgets import QFileDialog, QMessageBox
        text = self.history_text.toPlainText()
        if not text.strip():
            QMessageBox.information(self, '提示', '历史记录为空，无法导出！')
            return
        file_path, _ = QFileDialog.getSaveFileName(self, '导出历史记录', 'history.txt', 'Text Files (*.txt)')
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(text)
                QMessageBox.information(self, '导出成功', f'历史记录已保存到：\n{file_path}')
            except Exception as e:
                QMessageBox.warning(self, '导出失败', f'保存文件时出错：{str(e)}')

    def load_model(self):
        try:
            self.asr.load('asr_model_final.pth')
            self.model_loaded = True
            self.result_text.setText('模型加载成功！')
            self.record_btn.setEnabled(True)
            self.upload_btn.setEnabled(True)
            self.realtime_btn.setEnabled(True)
        except Exception as e:
            self.result_text.setText(f'模型加载失败: {str(e)}')

    def start_recording(self):
        if self.recording:
            return
        # 如果当前有未归档的会话结果，保存并清空
        self._archive_result_text_if_any()
        self.result_text.setText('正在录音...')
        self.recording = True
        self.current_mode = 'record'
        self.record_btn.setEnabled(False)
        # 禁用其它启动按钮，避免冲突
        self.upload_btn.setEnabled(False)
        self.realtime_btn.setEnabled(False)
        self.update_stop_button_state()
        self._record_thread = threading.Thread(target=self.record_and_recognize, daemon=True)
        self._record_thread.start()

    def stop_recording(self):
        # 停止录音模式
        if self.current_mode == 'record' and self.recording:
            self.recording = False
            self.update_stop_button_state()
            return
        # 停止实时模式
        if self.current_mode == 'realtime' and self.realtime_active:
            self.realtime_active = False
            self.update_stop_button_state()
            # 线程会在退出时恢复按钮状态
            return

    def record_and_recognize(self):
        import time
        import tempfile
        import wave
        samplerate = 16000
        max_duration = 60  # 最长录音秒数，防止极端情况
        try:
            print('[DEBUG] 录音线程已启动（仅最终识别模式）')
            frames = []
            lock = threading.Lock()
            start_time = time.time()
            last_frame_update = [start_time]
            def callback(indata, frames_count, time_info, status):
                if not self.recording or (time.time() - start_time) > max_duration:
                    raise sd.CallbackStop()
                with lock:
                    frames.append(indata.copy())
                # 每隔 0.5 秒打印一次当前音量（便于排查麦克风是否接收到声音）
                import math
                now_cb = time.time()
                if now_cb - last_frame_update[0] >= 0.5:
                    last_frame_update[0] = now_cb
                    try:
                        samples = indata.flatten().astype('int16')
                        rms = math.sqrt((samples.astype(float) ** 2).mean()) / 32768.0
                        print(f"[DEBUG] callback 音量: rms={rms:.6f}")
                    except Exception as e:
                        print(f"[DEBUG] callback 计算音量异常: {e}")
            with sd.InputStream(samplerate=samplerate, channels=1, dtype='int16', callback=callback):
                while self.recording and (time.time() - start_time) < max_duration:
                    time.sleep(0.1)
            # 录音结束后，合并音频并做一次最终识别
            with lock:
                if frames:
                    final_audio = np.concatenate(frames, axis=0)
                    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
                    with wave.open(tmp.name, 'wb') as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(samplerate)
                        wf.writeframes(final_audio.tobytes())
                    print(f"[DEBUG] 提交最终识别: frames={final_audio.shape}, elapsed={time.time()-start_time:.2f}s")
                    # 最终识别为非会话（非实时会话）模式，直接作为最终结果写入历史
                    self.display_result(tmp.name, is_final=True, in_session=False)
        except Exception as e:
            self.__class__.error_ready.emit(f'录音失败: {str(e)}')
        finally:
            self.recording = False
            self.current_mode = 'idle'
            self.record_btn.setEnabled(True)
            self.upload_btn.setEnabled(True)
            self.realtime_btn.setEnabled(True)
            self.update_stop_button_state()


    def upload_audio(self):
        # 在启动新的识别前，保存并清空之前的会话内容（如果有）
        self._archive_result_text_if_any()
        file_dialog = QFileDialog(self)
        file_dialog.setNameFilter('WAV Files (*.wav)')
        if file_dialog.exec():
            selected_files = file_dialog.selectedFiles()
            if selected_files:
                    self.display_result(selected_files[0], is_final=True, in_session=False)
    def display_result(self, audio_path, is_final=False, in_session=False):
        fixed_path = self.ensure_16bit_wav(audio_path)
        def infer_thread():
            try:
                # 先检查音频是否有实际语音能量，静默的片段会被过滤掉，减少误触发
                if not self._is_audio_speech(fixed_path):
                    print('[DEBUG] 音频被判断为静默，跳过推理')
                    # 如果这是最终识别（录音停止），但之前有中间结果，则退回使用最后的中间结果作为最终结果写入历史
                    if is_final and getattr(self, '_last_displayed_result', '') and not in_session:
                        print('[DEBUG] 最终音频静默，使用最近中间结果作为最终结果')
                        self.result_ready.emit(self._last_displayed_result, True, False)
                        self._last_displayed_result = ''
                    return
                result = self.asr.infer(fixed_path)
                print(f"[DEBUG] 推理完成: result={result!r}, is_final={is_final}, in_session={in_session}")
                self.result_ready.emit(result, is_final, in_session)
            except Exception as e:
                self.error_ready.emit(f'识别失败: {str(e)}')
            finally:
                # 尝试移除由 ensure_16bit_wav 或录音生成的临时文件
                try:
                    if fixed_path != audio_path and os.path.exists(fixed_path):
                        os.remove(fixed_path)
                except Exception:
                    pass
                try:
                    import tempfile as _temp
                    tmpdir = os.path.abspath(_temp.gettempdir())
                    if os.path.exists(audio_path) and os.path.abspath(audio_path).startswith(tmpdir):
                        os.remove(audio_path)
                except Exception:
                    pass
        threading.Thread(target=infer_thread, daemon=True).start()

    def _on_result_ready(self, result, is_final, in_session=False):
        # 基本过滤
        if not result or not result.strip():
            return
        result = result.strip()

        # 如果是实时会话中的分段结果，追加到当前会话结果中，并且暂不写入历史
        if in_session:
            # 直接追加，保留之前的文本
            self.result_text.append(result)
            self._session_has_content = True
            return

        # 如果是中间结果（非最终），只在结果更长且达到一定长度时更新界面，避免被短暂噪声刷新
        if not is_final:
            # 接受长度 >= 2 的短句更新（避免只显示 1 个字），但仍要求比当前显示更长
            if len(result) < 2:
                return
            if len(result) <= len(self._last_displayed_result):
                return
            self.result_text.setText(result)
            self._last_displayed_result = result
            return

        # 最终结果：直接显示并写入历史
        self.result_text.setText(result)
        # 添加到历史记录
        from datetime import datetime
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        history_entry = f'{now}\n{result}\n' + '-'*32 + '\n'
        self.history_text.append(history_entry)
        # 清除临时缓存
        self._last_displayed_result = ''
        # 结束任何会话标记
        self._session_has_content = False

    def _on_error_ready(self, msg):
        self.result_text.setText(msg)

    def start_realtime(self):
        """开始实时短句识别，会在每句停顿后自动识别并追加到当前会话显示中（不会立即写入历史）。"""
        if self.realtime_active:
            return
        # 在启动新的会话前，如果有未归档内容，先保存到历史并清空
        self._archive_result_text_if_any()
        self.current_mode = 'realtime'
        self.realtime_active = True
        self.realtime_btn.setEnabled(False)
        self.record_btn.setEnabled(False)
        self.upload_btn.setEnabled(False)
        self.update_stop_button_state()
        self._realtime_thread = threading.Thread(target=self._realtime_loop, daemon=True)
        self._realtime_thread.start()

    def _realtime_loop(self):
        import time
        import tempfile
        import wave
        samplerate = 16000
        chunk_dur = 0.2
        chunk_size = int(chunk_dur * samplerate)
        silence_threshold = 0.008
        min_speech_dur = 0.3
        max_speech_dur = 15
        buffer_chunks = []
        speech_started = False
        silence_counter = 0
        try:
            with sd.InputStream(samplerate=samplerate, channels=1, dtype='int16') as stream:
                last_time = time.time()
                while self.realtime_active:
                    data, overflow = stream.read(chunk_size)
                    now = time.time()
                    # 计算rms
                    try:
                        samples = data.flatten().astype('int16')
                        rms = (np.sqrt((samples.astype(float) ** 2).mean()) / 32768.0) if samples.size>0 else 0.0
                    except Exception:
                        rms = 0.0
                    if rms >= silence_threshold:
                        buffer_chunks.append(data.copy())
                        speech_started = True
                        silence_counter = 0
                    else:
                        if speech_started:
                            silence_counter += 1
                    # 判断是否为一句话结束（已经有足够语音且静默持续超过阈值）
                    if speech_started and (silence_counter * chunk_dur) >= 0.6:
                        # 合并并提交识别
                        audio = np.concatenate(buffer_chunks, axis=0)
                        duration = audio.shape[0] / samplerate
                        if duration >= min_speech_dur:
                            tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
                            with wave.open(tmp.name, 'wb') as wf:
                                wf.setnchannels(1)
                                wf.setsampwidth(2)
                                wf.setframerate(samplerate)
                                wf.writeframes(audio.tobytes())
                            print(f"[DEBUG] 实时短句触发识别: duration={duration:.2f}s")
                            # 标记为会话内短句识别，识别结果追加到当前会话
                            self.display_result(tmp.name, is_final=True, in_session=True)
                            self._session_has_content = True
                        buffer_chunks = []
                        speech_started = False
                        silence_counter = 0
                    # 防止单句过长导致不可控
                    if speech_started and (len(buffer_chunks) * chunk_dur) > max_speech_dur:
                        buffer_chunks = []
                        speech_started = False
                        silence_counter = 0
                    time.sleep(0.01)
        except Exception as e:
            self.error_ready.emit(f'实时识别失败: {str(e)}')
        finally:
            self.realtime_active = False
            self.current_mode = 'idle'
            self.record_btn.setEnabled(True)
            self.upload_btn.setEnabled(True)
            self.realtime_btn.setEnabled(True)
            self.update_stop_button_state()

    def _archive_result_text_if_any(self):
        """如果当前 result_text 有未归档的会话内容，则保存到历史并清空显示。"""
        txt = self.result_text.toPlainText().strip()
        if not txt:
            return
        from datetime import datetime
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        history_entry = f'{now}\n{txt}\n' + '-'*32 + '\n'
        self.history_text.append(history_entry)
        self.result_text.clear()
        self._session_has_content = False

    def ensure_16bit_wav(self, audio_path):
        import wave
        import tempfile
        try:
            with wave.open(audio_path, 'rb') as wf:
                sampwidth = wf.getsampwidth()
                if sampwidth == 2:
                    return audio_path
                n_channels = wf.getnchannels()
                framerate = wf.getframerate()
                n_frames = wf.getnframes()
                audio_data = wf.readframes(n_frames)
                import numpy as np
                if sampwidth == 3:
                    a = np.frombuffer(audio_data, dtype=np.uint8).reshape(-1, 3)
                    ints = (a[:,0].astype(np.uint32) | (a[:,1].astype(np.uint32)<<8) | (a[:,2].astype(np.uint32)<<16))
                    ints = ints.astype(np.int32)
                    ints[ints >= 0x800000] -= 0x1000000
                    audio16 = (ints / 2**8).astype(np.int16)
                elif sampwidth == 4:
                    audio32 = np.frombuffer(audio_data, dtype=np.int32)
                    audio16 = (audio32 / 2**16).astype(np.int16)
                else:
                    raise ValueError(f'不支持的WAV位深: {sampwidth*8}位')
                temp = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
                with wave.open(temp.name, 'wb') as wf2:
                    wf2.setnchannels(n_channels)
                    wf2.setsampwidth(2)
                    wf2.setframerate(framerate)
                    wf2.writeframes(audio16.tobytes())
                return temp.name
        except Exception:
            return audio_path

    # 已移除准确率相关方法

    def _is_audio_speech(self, audio_path, rms_threshold=0.008, peak_threshold=500):
        """简单的能量检测：返回 True 表示存在语音能量（不过滤），False 表示静默（可安全忽略）。
        rms_threshold: 归一化 RMS 阈值（相对于 int16 的 32768），peak_threshold: 峰值阈值（绝对值）。
        """
        import wave
        try:
            with wave.open(audio_path, 'rb') as wf:
                n_frames = wf.getnframes()
                if n_frames == 0:
                    return False
                audio_data = wf.readframes(n_frames)
            import numpy as np
            samples = np.frombuffer(audio_data, dtype=np.int16)
            if samples.size == 0:
                return False
            rms = np.sqrt(np.mean(samples.astype(np.float64) ** 2)) / 32768.0
            peak = np.max(np.abs(samples))
            print(f"[DEBUG] _is_audio_speech: rms={rms:.6f}, peak={peak}")
            if rms >= rms_threshold or peak >= peak_threshold:
                return True
            return False
        except Exception:
            # 若无法读取文件，为安全起见返回 True（允许推理），但通常不应发生
            return True

def main():

    app = QApplication(sys.argv)
    window = SpeechRecognizerUI()
    window.show()
    sys.exit(app.exec())

if __name__ == '__main__':
    main()