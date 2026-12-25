import threading
import subprocess
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import soundfile as sf
import sounddevice as sd
import math
import os
import json
from datetime import datetime

class AudioDeck:
    def __init__(self, sample_rate=48000):
        self.sr = sample_rate
        self.data = None
        self.playing = False
        self.pos = 0.0
        self.pitch = 1.0
        self.volume = 0.8
        self.bpm = 120.0
        self.cue_point = 0.0
        self.sola_tail = None
        self.ola_stream = np.zeros((0, 2), dtype='float32')
        self.ola_overlap = np.zeros((0, 2), dtype='float32')
        self.ola_stream = np.zeros((0, 2), dtype='float32')
        self.ola_overlap = np.zeros((0, 2), dtype='float32')
        self.hot_cues = [None, None, None, None]
        self.eq_low = 1.0
        self.eq_mid = 1.0
        self.eq_high = 1.0
        self.current_level = 0.0
        self.last_chunk = np.zeros((1024, 2), dtype="float32")
        self.scratching = False
        self.key_lock = True
        self.sola_tail = None
        self.ola_stream = np.zeros((0, 2), dtype='float32')
        self.ola_overlap = np.zeros((0, 2), dtype='float32')
        self.ola_stream = np.zeros((0, 2), dtype='float32')
        self.ola_overlap = np.zeros((0, 2), dtype='float32')
        self.kl_data = None
        self.kl_rate = 1.0
        self.kl_busy = False
        self.kl_req_rate = None
        self.scratch_delta = 0.0

    def reset_sola(self):
        pass

    def load_file(self, filepath):
        self.kl_data = None
        self.kl_rate = 1.0
        self.kl_req_rate = None
        data, orig_sr = sf.read(filepath, dtype='float32')
        if data.ndim == 1:
            data = np.column_stack((data, data))
        if orig_sr != self.sr:
            indices = np.round(np.arange(0, len(data), orig_sr / self.sr)).astype(int)
            indices = indices[indices < len(data)]
            data = data[indices]
        self.data = data
        self.pos = 0.0
        self.cue_point = 0.0
        self.sola_tail = None
        self.ola_stream = np.zeros((0, 2), dtype='float32')
        self.ola_overlap = np.zeros((0, 2), dtype='float32')
        self.ola_stream = np.zeros((0, 2), dtype='float32')
        self.ola_overlap = np.zeros((0, 2), dtype='float32')
        self.hot_cues = [None, None, None, None]
        self.estimate_bpm()

    def estimate_bpm(self):
        if self.data is None:
            return
        sample_len = min(len(self.data), self.sr * 30)
        mono = np.mean(self.data[:sample_len], axis=1)
        envelope = np.abs(mono[::441])
        diff = np.diff(envelope)
        peaks = np.where(diff > np.std(diff) * 2.5)[0]
        if len(peaks) > 2:
            intervals = np.diff(peaks) / 100.0
            valid_intervals = intervals[(intervals > 0.3) & (intervals < 1.0)]
            if len(valid_intervals) > 0:
                avg_beat = np.median(valid_intervals)
                self.bpm = round(60.0 / avg_beat, 1)

    def get_audio_chunk(self, frames):
        if not self.playing or self.data is None:
            self.current_level = 0.0
            return np.zeros((frames, 2), dtype='float32')

        if self.scratching:
            step = self.scratch_delta
            indices = np.clip((self.pos + np.arange(frames) * step).astype(int), 0, len(self.data) - 1)
            self.pos = float(indices[-1])
            self.scratch_delta *= 0.85
            chunk = self.data[indices].copy()
        elif self.key_lock and abs(self.pitch - 1.0) > 0.002:
            # Sabit-Imlecli ve Sabit-Guclu (sin^2 + cos^2 = 1) Kesintisiz WSOLA Motoru
            W = 4096
            H_out = W // 2
            search = 512

            while len(self.ola_stream) < frames:
                src_pos = int(self.pos)
                if src_pos + W + search >= len(self.data):
                    self.playing = False
                    self.pos = 0.0
                    self.ola_stream = np.zeros((0, 2), dtype='float32')
                    self.ola_overlap = np.zeros((0, 2), dtype='float32')
                    self.current_level = 0.0
                    return np.zeros((frames, 2), dtype='float32')

                best_pos = src_pos
                if len(self.ola_overlap) == H_out:
                    s_min = max(0, src_pos - search)
                    s_max = min(len(self.data) - W, src_pos + search)
                    if s_max > s_min:
                        ref = self.ola_overlap[::4, 0]
                        cand = self.data[s_min:s_max + H_out:4, 0]
                        corr = np.correlate(cand, ref, mode='valid')
                        if len(corr) > 0:
                            best_pos = s_min + int(np.argmax(corr)) * 4

                grain = self.data[best_pos:best_pos + W].astype('float32')
                # Sabit guc penceresi: sin(x) ile gecis yapildiginda genlik dalgalanmasi (titreme) sifir olur
                win = np.sin(np.linspace(0.0, np.pi, W, dtype='float32'))[:, None]
                w_grain = grain * win

                if len(self.ola_overlap) == H_out:
                    out_half = self.ola_overlap + w_grain[:H_out]
                else:
                    out_half = grain[:H_out]

                self.ola_overlap = w_grain[H_out:].copy()
                self.ola_stream = np.vstack((self.ola_stream, out_half))
                # Imlec sadece sabit adim kadar ilerler, asla geri sicramaz
                self.pos += H_out * self.pitch

            chunk = self.ola_stream[:frames].copy()
            self.ola_stream = self.ola_stream[frames:]
        else:
            step = self.pitch
            indices = (self.pos + np.arange(frames) * step).astype(int)
            if indices[-1] >= len(self.data):
                self.playing = False
                self.pos = 0.0
                self.current_level = 0.0
                return np.zeros((frames, 2), dtype='float32')
            self.pos += frames * step
            chunk = self.data[indices].copy()

        if self.eq_low != 1.0 or self.eq_mid != 1.0 or self.eq_high != 1.0:
            kernel = np.ones(35) / 35
            low_l = np.convolve(chunk[:, 0], kernel, mode='same')
            low_r = np.convolve(chunk[:, 1], kernel, mode='same')
            low = np.column_stack((low_l, low_r))
            high = chunk - np.column_stack((
                np.convolve(chunk[:, 0], np.ones(5)/5, mode='same'),
                np.convolve(chunk[:, 1], np.ones(5)/5, mode='same')
            ))
            mid = chunk - low - high
            chunk = (low * self.eq_low) + (mid * self.eq_mid) + (high * self.eq_high)

        out = chunk * self.volume
        self.last_chunk = out.copy()
        self.current_level = min(1.0, float(np.sqrt(np.mean(out**2)) * 2.5))
        return out


THEMES = {
    'Cyber Neon (Şimdiki)': {
        'bg': '#121218', 'panel': '#1b1b26', 'mixer': '#16161f', 'box': '#0d0d12',
        'deck_a': '#00f2fe', 'deck_b': '#ff4b2b', 'text': '#ffffff', 'subtext': '#aaaaaa'
    },
    'Classic Winamp': {
        'bg': '#191c24', 'panel': '#242936', 'mixer': '#1e222d', 'box': '#0b0e14',
        'deck_a': '#00ff00', 'deck_b': '#ffaa00', 'text': '#e6ffe6', 'subtext': '#8fbc8f'
    },
    'Light Studio (Açık)': {
        'bg': '#e4e8f0', 'panel': '#f4f6fa', 'mixer': '#dce1eb', 'box': '#ffffff',
        'deck_a': '#0284c7', 'deck_b': '#e11d48', 'text': '#1e293b', 'subtext': '#475569'
    }
}

class RoundButton(tk.Canvas):
    def __init__(self, parent, text, color, command, size=40, bg='#1b1b26', text_color='#ffffff', fill_color='#252534'):
        super().__init__(parent, width=size, height=size, bg=bg, highlightthickness=0, cursor='hand2')
        self.text = text
        self.color = color
        self.command = command
        self.size = size
        self.text_color = text_color
        self.fill_color = fill_color
        self.active = False
        self.hover = False
        self.bind('<Button-1>', lambda e: self.command())
        self.bind('<Enter>', lambda e: self.set_hover(True))
        self.bind('<Leave>', lambda e: self.set_hover(False))
        self.draw()

    def set_hover(self, state):
        self.hover = state
        self.draw()

    def set_active(self, state, active_bg=None, active_fg='#121218'):
        self.active = state
        if active_bg:
            self.active_bg = active_bg
        self.active_fg = active_fg
        self.draw()

    def draw(self):
        self.delete('all')
        cx, cy = self.size / 2, self.size / 2
        r = (self.size / 2) - 3
        bg_c = getattr(self, 'active_bg', self.color) if self.active else ('#323246' if self.hover else self.fill_color)
        fg_c = getattr(self, 'active_fg', '#121218') if self.active else self.text_color
        ring_w = 3 if (self.active or self.hover) else 2
        self.create_oval(cx-r, cy-r, cx+r, cy+r, fill=bg_c, outline=self.color, width=ring_w)
        self.create_text(cx, cy, text=self.text, fill=fg_c, font=('Arial', 7, 'bold'))

class RotaryKnob(tk.Canvas):
    def __init__(self, parent, label, min_val, max_val, init_val, color, command, size=36, bg='#16161f'):
        super().__init__(parent, width=size, height=size+14, bg=bg, highlightthickness=0, cursor='hand2')
        self.min_val = min_val
        self.max_val = max_val
        self.init_val = init_val
        self.val = init_val
        self.color = color
        self.command = command
        self.size = size
        self.label = label
        self.last_y = 0
        self.bind('<Button-1>', self.on_press)
        self.bind('<B1-Motion>', self.on_drag)
        self.bind('<Double-Button-1>', self.on_reset)
        self.draw()

    def on_press(self, event):
        self.last_y = event.y

    def on_drag(self, event):
        dy = self.last_y - event.y
        self.last_y = event.y
        step = (self.max_val - self.min_val) / 100.0
        self.val = max(self.min_val, min(self.max_val, self.val + dy * step))
        self.command(self.val)
        self.draw()

    def on_reset(self, event):
        self.val = self.init_val
        self.command(self.val)
        self.draw()

    def draw(self):
        self.delete('all')
        cx, cy = self.size / 2, self.size / 2
        r = (self.size / 2) - 4
        ratio = (self.val - self.min_val) / (self.max_val - self.min_val)
        self.create_oval(cx-r, cy-r, cx+r, cy+r, fill='#0d0d12', outline='#2e2e3e', width=2)
        self.create_arc(cx-r, cy-r, cx+r, cy+r, start=225, extent=-270*ratio, style='arc', outline=self.color, width=3)
        ir = r - 5
        self.create_oval(cx-ir, cy-ir, cx+ir, cy+ir, fill='#252534', outline='#121218', width=1)
        angle_deg = -135 + (ratio * 270)
        rad = math.radians(angle_deg - 90)
        self.create_line(cx, cy, cx + ir * 0.85 * math.cos(rad), cy + ir * 0.85 * math.sin(rad), fill=self.color, width=2)
        self.create_text(cx, self.size + 6, text=self.label, fill='#aaa', font=('Arial', 7, 'bold'))

class TransitionsCloneApp:
    def __init__(self, root):
        self.root = root
        self.root.title('Sahne DJ - Complete Studio')
        try:
            _ic = tk.PhotoImage(file='/usr/share/pixmaps/sahne-dj.png')
            self.root.iconphoto(True, _ic)
        except Exception:
            pass
        self.root.geometry('1280x940')
        self.current_theme = THEMES['Cyber Neon (Şimdiki)']
        self.root.configure(bg=self.current_theme['bg'])

        self.sr = 48000
        self.deck_a = AudioDeck(self.sr)
        self.deck_b = AudioDeck(self.sr)
        self.crossfader_val = 0.0
        self.angle_a = 0
        self.angle_b = 0
        self.latest_chunk = np.zeros((1024, 2), dtype='float32')
        self.peak_heights = [0.0] * 32

        self.recording = False
        self.recorded_chunks = []
        self.auto_dj = False
        self.auto_dj_transitioning = False
        self.auto_dj_index = -1
        self.autodj_fade_sec = 8.0
        self.tempo_min = 0.88
        self.tempo_max = 1.15
        self.wave_zoom_sec = 5.0
        self.fx_echo = 0.0
        self.fx_filter = 0.0
        self.echo_buf = np.zeros((int(self.sr * 0.35), 2), dtype='float32')
        self.echo_idx = 0
        self.sfx_queue = np.zeros((0, 2), dtype='float32')

        self.library_files = {}
        self.playlist_files = {}

        self.setup_ui()
        self.bind_shortcuts()
        self.start_audio_stream()
        self.update_visuals()

    def bind_shortcuts(self):
        self.root.bind('<KeyPress-a>', lambda e: self.toggle_play(self.deck_a) if not isinstance(e.widget, tk.Entry) else None)
        self.root.bind('<KeyPress-l>', lambda e: self.toggle_play(self.deck_b) if not isinstance(e.widget, tk.Entry) else None)
        self.root.bind('<Left>', lambda e: self.nudge_crossfader(-0.1))
        self.root.bind('<Right>', lambda e: self.nudge_crossfader(0.1))
        self.root.bind('<space>', lambda e: self.toggle_both() if not isinstance(e.widget, (tk.Listbox, tk.Entry)) else None)

    def nudge_crossfader(self, delta):
        new_val = max(-1.0, min(1.0, round(self.crossfader_val + delta, 2)))
        self.crossfader_val = new_val
        self.cf_slider.set(new_val)

    def toggle_both(self):
        if self.deck_a.playing or self.deck_b.playing:
            self.deck_a.playing = False
            self.deck_b.playing = False
        else:
            if self.deck_a.data is not None: self.deck_a.playing = True
            if self.deck_b.data is not None: self.deck_b.playing = True

    def toggle_autodj(self):
        self.auto_dj = not self.auto_dj
        if self.auto_dj:
            self.btn_autodj.config(text='AUTO-DJ: AÇIK', bg='#00e676', fg='#121218')
            if not self.deck_a.playing and not self.deck_b.playing and self.play_listbox.size() > 0:
                self.auto_dj_index = 0
                name = self.play_listbox.get(0)
                self.load_track_direct(self.deck_a, self.ui_a, name, self.playlist_files[name])
                self.crossfader_val = -1.0
                self.cf_slider.set(-1.0)
                self.deck_a.playing = True
        else:
            self.btn_autodj.config(text='AUTO-DJ: KAPALI', bg='#2c2c3e', fg='#a6adc8')
            self.auto_dj_transitioning = False

    def load_track_direct(self, deck, ui, name, path):
        deck.load_file(path)
        ui['lbl_title'].config(text=name[:28])
        ui['lbl_bpm'].config(text=f'{deck.bpm} BPM')
        self.draw_waveform(deck, ui['wave'], ui['color'])

    def smooth_crossfade(self, target_cf, step):
        if not self.auto_dj:
            self.auto_dj_transitioning = False
            return
        diff = target_cf - self.crossfader_val
        if abs(diff) <= abs(step):
            self.crossfader_val = target_cf
            self.cf_slider.set(target_cf)
            if target_cf == 1.0:
                self.deck_a.playing = False
            elif target_cf == -1.0:
                self.deck_b.playing = False
            self.auto_dj_transitioning = False
        else:
            self.crossfader_val = round(self.crossfader_val + step, 3)
            self.cf_slider.set(self.crossfader_val)
            self.root.after(100, lambda: self.smooth_crossfade(target_cf, step))

    def check_autodj(self):
        if not self.auto_dj or self.auto_dj_transitioning or self.play_listbox.size() == 0:
            return
        active_deck = self.deck_a if self.crossfader_val <= 0 else self.deck_b
        next_deck = self.deck_b if active_deck == self.deck_a else self.deck_a
        next_ui = self.ui_b if active_deck == self.deck_a else self.ui_a
        target_cf = 1.0 if active_deck == self.deck_a else -1.0
        if active_deck.playing and active_deck.data is not None:
            remain = (len(active_deck.data) - active_deck.pos) / self.sr
            trig = self.autodj_fade_sec + 1.5
            if 0.5 < remain <= trig:
                self.auto_dj_transitioning = True
                self.auto_dj_index = (self.auto_dj_index + 1) % self.play_listbox.size()
                self.play_listbox.selection_clear(0, tk.END)
                self.play_listbox.selection_set(self.auto_dj_index)
                next_name = self.play_listbox.get(self.auto_dj_index)
                self.load_track_direct(next_deck, next_ui, next_name, self.playlist_files[next_name])
                next_deck.playing = True
                steps = max(10.0, self.autodj_fade_sec * 10.0)
                step = (2.0 / steps) if target_cf > self.crossfader_val else -(2.0 / steps)
                self.smooth_crossfade(target_cf, step)

    def toggle_record(self):
        if not self.recording:
            self.recorded_chunks = []
            self.recording = True
            self.btn_rec.config(text='■ KAYDI BİTİR', bg='#ff1744', fg='white')
        else:
            self.recording = False
            self.btn_rec.config(text='● REC', bg='#2c2c3e', fg='#ff4b2b')
            if len(self.recorded_chunks) > 0:
                full_audio = np.concatenate(self.recorded_chunks, axis=0)
                desk_dir = os.path.expanduser('~/Masaüstü') if os.path.exists(os.path.expanduser('~/Masaüstü')) else os.path.expanduser('~/Desktop')
                os.makedirs(desk_dir, exist_ok=True)
                filename = os.path.join(desk_dir, f"DJ_Mix_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav")
                sf.write(filename, full_audio, self.sr)
                messagebox.showinfo('Kayıt Tamamlandı', f'Miksiniz masaüstüne kaydedildi:\n{filename}')
            self.recorded_chunks = []

    def start_audio_stream(self):
        def callback(outdata, frames, time, status):
            cf = self.crossfader_val
            mult_a = 1.0 if cf <= 0 else (1.0 - cf)
            mult_b = 1.0 if cf >= 0 else (1.0 + cf)
            out_a = self.deck_a.get_audio_chunk(frames) * mult_a
            out_b = self.deck_b.get_audio_chunk(frames) * mult_b
            mixed = out_a + out_b
            if self.fx_filter > 0.02:
                k_sz = max(3, int(self.fx_filter * 45) | 1)
                kern = np.ones(k_sz, dtype='float32') / k_sz
                mixed = np.column_stack((np.convolve(mixed[:, 0], kern, mode='same'), np.convolve(mixed[:, 1], kern, mode='same')))
            if self.fx_echo > 0.02:
                blen = len(self.echo_buf)
                idxs = (self.echo_idx + np.arange(frames)) % blen
                delayed = self.echo_buf[idxs]
                mixed = mixed + delayed * (self.fx_echo * 0.65)
                self.echo_buf[idxs] = mixed * 0.55
                self.echo_idx = (self.echo_idx + frames) % blen
            if len(self.sfx_queue) > 0:
                take = min(frames, len(self.sfx_queue))
                mixed[:take] += self.sfx_queue[:take]
                self.sfx_queue = self.sfx_queue[take:]
            mixed = np.clip(mixed, -1.0, 1.0)
            self.latest_chunk = mixed.copy()
            if self.recording:
                self.recorded_chunks.append(mixed.copy())
            outdata[:] = mixed
        self.stream = sd.OutputStream(samplerate=self.sr, channels=2, callback=callback, blocksize=1024)
        self.stream.start()

    def save_layout_disk(self):
        try:
            state = {
                'geometry': self.root.geometry(),
                'v_sashes': [self.v_paned.sash_coord(i) for i in range(2)],
                'h_sashes': [self.main_frame.sash_coord(i) for i in range(2)],
                'l_sashes': [self.lists_frame.sash_coord(0)]
            }
            with open(os.path.expanduser('~/.transitions_dj_layout.json'), 'w', encoding='utf-8') as f:
                json.dump(state, f)
        except Exception:
            pass

    def load_layout_disk(self):
        lf = os.path.expanduser('~/.transitions_dj_layout.json')
        if os.path.exists(lf):
            try:
                with open(lf, 'r', encoding='utf-8') as f:
                    state = json.load(f)
                if 'geometry' in state:
                    self.root.geometry(state['geometry'])
                self.root.update_idletasks()
                for i, coord in enumerate(state.get('v_sashes', [])):
                    self.v_paned.sash_place(i, coord[0], coord[1])
                for i, coord in enumerate(state.get('h_sashes', [])):
                    self.main_frame.sash_place(i, coord[0], coord[1])
                for i, coord in enumerate(state.get('l_sashes', [])):
                    self.lists_frame.sash_place(i, coord[0], coord[1])
            except Exception:
                pass

    def on_closing(self):
        self.save_layout_disk()
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass
        self.root.destroy()

    def switch_tab(self, tab_name):
        for name, frame in self.tabs.items():
            frame.pack_forget()
        self.tabs[tab_name].pack(fill='both', expand=True)
        for name, btn in self.tab_buttons.items():
            if name == tab_name:
                btn.config(bg=self.current_theme['deck_a'], fg='#121218')
            else:
                btn.config(bg='#2c2c3e', fg='white')

    def show_donate(self):
        win = tk.Toplevel(self.root)
        win.title('Projeye Destek Ol - Sahne DJ')
        win.geometry('440x305')
        win.configure(bg='#181822')
        win.resizable(False, False)
        win.transient(self.root)

        tk.Label(win, text='☕ SAHNE DJ PROJESİNE DESTEK OLUN', fg='#ffbe0b', bg='#181822', font=('Arial', 11, 'bold')).pack(pady=(16, 6))
        tk.Label(win, text='Uygulamanın geliştirilmesine katkıda bulunmak için\naşağıdaki banka hesabını kullanabilirsiniz:', fg='#cccccc', bg='#181822', font=('Arial', 9)).pack(pady=(0, 12))

        card = tk.Frame(win, bg='#222230', padx=14, pady=12)
        card.pack(fill='x', padx=20)

        tk.Label(card, text='Banka: Ziraat Bankası', fg='#00f2fe', bg='#222230', font=('Arial', 9, 'bold')).pack(anchor='w')
        tk.Label(card, text='Alıcı: Oğuz Ertürk', fg='#ffffff', bg='#222230', font=('Arial', 9, 'bold')).pack(anchor='w', pady=(3, 6))

        iban_str = 'TR0001004007107314115006'
        iban_entry = tk.Entry(card, font=('Consolas', 10, 'bold'), bg='#121218', fg='#ffbe0b', relief='flat', justify='center')
        iban_entry.insert(0, iban_str)
        iban_entry.configure(state='readonly')
        iban_entry.pack(fill='x', ipady=5)

        status_lbl = tk.Label(win, text='', fg='#00ff88', bg='#181822', font=('Arial', 8, 'bold'))
        status_lbl.pack(pady=(6, 0))

        def copy_text(val, msg):
            self.root.clipboard_clear()
            self.root.clipboard_append(val)
            self.root.update()
            status_lbl.config(text=msg)

        btn_box = tk.Frame(win, bg='#181822')
        btn_box.pack(pady=10)
        tk.Button(btn_box, text='📋 IBAN Kopyala', bg='#ffbe0b', fg='#121218', font=('Arial', 9, 'bold'), relief='flat', padx=12, pady=4,
                  command=lambda: copy_text(iban_str, '✓ IBAN panoya kopyalandı!')).pack(side='left', padx=6)
        tk.Button(btn_box, text='👤 Alıcı Adı Kopyala', bg='#2c2c3e', fg='#ffffff', font=('Arial', 9, 'bold'), relief='flat', padx=12, pady=4,
                  command=lambda: copy_text('Oğuz Ertürk', '✓ Alıcı adı panoya kopyalandı!')).pack(side='left', padx=6)
        tk.Button(btn_box, text='✖ Kapat', bg='#ff4b2b', fg='#ffffff', font=('Arial', 9, 'bold'), relief='flat', padx=12, pady=4,
                  command=win.destroy).pack(side='left', padx=6)

    def setup_ui(self):
        self.header = tk.Frame(self.root, bg='#181822', height=42)
        self.header.pack(fill='x')
        tk.Label(self.header, text='SAHNE DJ', fg='#00f2fe', bg='#181822', font=('Helvetica', 13, 'bold')).pack(side='left', padx=18, pady=6)

        self.tab_buttons = {}
        for tab_id, label in [('studio', 'DJ STÜDYO (ANA EKRAN)'), ('settings', 'AYARLAR & TEMA')]:
            b = tk.Button(self.header, text=label, font=('Arial', 9, 'bold'), relief='flat', padx=12, pady=3,
                          command=lambda t=tab_id: self.switch_tab(t))
            b.pack(side='left', padx=4, pady=4)
            self.tab_buttons[tab_id] = b

        tk.Button(self.header, text='☕ DESTEK OL', bg='#ffbe0b', fg='#121218', font=('Arial', 9, 'bold'), relief='flat', padx=12, pady=3, command=self.show_donate).pack(side='left', padx=16, pady=4)

        tk.Button(self.header, text='HAKKINDA', bg='#2c2c3e', fg='#00f2fe', font=('Arial', 9, 'bold'), relief='flat', padx=10, command=self.show_about).pack(side='right', padx=6, pady=4)
        self.btn_rec = tk.Button(self.header, text='● REC', bg='#2c2c3e', fg='#ff4b2b', font=('Arial', 9, 'bold'), relief='flat', padx=12, command=self.toggle_record)
        self.btn_rec.pack(side='right', padx=18, pady=4)

        self.btn_autodj = tk.Button(self.header, text='AUTO-DJ: KAPALI', bg='#2c2c3e', fg='#a6adc8', font=('Arial', 9, 'bold'), relief='flat', padx=10, command=self.toggle_autodj)
        self.btn_autodj.pack(side='right', padx=6, pady=4)
        tk.Button(self.header, text='ZOOM +', bg='#2c2c3e', fg='#00f2fe', font=('Arial', 8, 'bold'), relief='flat', padx=8,
                  command=lambda: self.adjust_wave_zoom(-1.0)).pack(side='right', padx=2, pady=4)
        tk.Button(self.header, text='ZOOM -', bg='#2c2c3e', fg='#00f2fe', font=('Arial', 8, 'bold'), relief='flat', padx=8,
                  command=lambda: self.adjust_wave_zoom(1.0)).pack(side='right', padx=2, pady=4)

        self.tabs = {}
        studio_tab = tk.Frame(self.root, bg=self.current_theme['bg'])
        self.tabs['studio'] = studio_tab

        self.v_paned = tk.PanedWindow(studio_tab, orient='vertical', bg='#2b2d3c', sashwidth=6, sashrelief='flat', opaqueresize=True)
        self.v_paned.pack(fill='both', expand=True, padx=12, pady=4)

        viz_frame = tk.Frame(self.v_paned, bg='#0d0d12')

        self.scroll_wave_a = tk.Canvas(viz_frame, height=26, bg='#0a0a0f', highlightthickness=1, highlightbackground='#252535', cursor='hand2')
        self.scroll_wave_a.pack(fill='x', padx=4, pady=1)
        self.scroll_wave_a.bind('<Button-1>', lambda e: self.seek_track(e, self.deck_a, self.scroll_wave_a))
        self.scroll_wave_a.bind('<B1-Motion>', lambda e: self.seek_track(e, self.deck_a, self.scroll_wave_a))

        self.scroll_wave_b = tk.Canvas(viz_frame, height=26, bg='#0a0a0f', highlightthickness=1, highlightbackground='#252535', cursor='hand2')
        self.scroll_wave_b.pack(fill='x', padx=4, pady=(1, 4))
        self.scroll_wave_b.bind('<Button-1>', lambda e: self.seek_track(e, self.deck_b, self.scroll_wave_b))
        self.scroll_wave_b.bind('<B1-Motion>', lambda e: self.seek_track(e, self.deck_b, self.scroll_wave_b))
        for sw in (self.scroll_wave_a, self.scroll_wave_b):
            sw.bind('<Button-4>', lambda e: self.adjust_wave_zoom(-0.8))
            sw.bind('<Button-5>', lambda e: self.adjust_wave_zoom(0.8))
            sw.bind('<MouseWheel>', lambda e: self.adjust_wave_zoom(-0.8 if e.delta > 0 else 0.8))
        self.v_paned.add(viz_frame, minsize=68)

        self.main_frame = tk.PanedWindow(self.v_paned, orient='horizontal', bg='#2b2d3c', sashwidth=6, sashrelief='flat', opaqueresize=True)
        self.ui_a = self.create_deck_ui(self.main_frame, self.deck_a, 'DECK A', self.current_theme['deck_a'], 'left')
        self.create_mixer_ui(self.main_frame)
        self.ui_b = self.create_deck_ui(self.main_frame, self.deck_b, 'DECK B', self.current_theme['deck_b'], 'right')
        self.v_paned.add(self.main_frame, minsize=210)

        bottom_lib = tk.Frame(self.v_paned, bg=self.current_theme['bg'], padx=4, pady=2)
        self.build_library_tab(bottom_lib)
        self.v_paned.add(bottom_lib, minsize=180)

        set_tab = tk.Frame(self.root, bg=self.current_theme['bg'], padx=30, pady=25)
        self.tabs['settings'] = set_tab
        self.build_settings_tab(set_tab)

        self.switch_tab('studio')
        self.load_settings_disk()
        self.root.protocol('WM_DELETE_WINDOW', self.on_closing)
        self.root.after(150, self.load_layout_disk)

    def build_library_tab(self, parent):
        top_bar = tk.Frame(parent, bg=self.current_theme['bg'])
        top_bar.pack(fill='x', pady=(0, 4))
        tk.Label(top_bar, text='MÜZİK KÜTÜPHANESİ & ÇALMA LİSTESİ', fg='white', bg=self.current_theme['bg'], font=('Arial', 11, 'bold')).pack(side='left')
        tk.Button(top_bar, text='KLASÖR TARA (MÜZİK EKLE)', bg='#00f2fe', fg='#121218', font=('Arial', 8, 'bold'), relief='flat', padx=10,
                  command=self.scan_music_folder).pack(side='right')

        self.lists_frame = tk.PanedWindow(parent, orient='horizontal', bg='#2b2d3c', sashwidth=6, sashrelief='flat', opaqueresize=True)
        self.lists_frame.pack(fill='both', expand=True)

        left_box = tk.LabelFrame(self.lists_frame, text='Müzik Kütüphanesi (Sürükle veya Çift Tıkla)', fg='#00f2fe', bg='#1b1b26', font=('Arial', 9, 'bold'), padx=8, pady=4)
        self.lists_frame.add(left_box, minsize=300, stretch='always')

        lib_search_row = tk.Frame(left_box, bg='#1b1b26')
        lib_search_row.pack(fill='x', pady=(0, 4))
        tk.Label(lib_search_row, text='Ara:', fg='#888', bg='#1b1b26', font=('Arial', 8, 'bold')).pack(side='left', padx=(0, 4))
        self.lib_search_var = tk.StringVar()
        self.lib_search_var.trace_add('write', lambda *a: self.filter_library())
        tk.Entry(lib_search_row, textvariable=self.lib_search_var, bg='#0d0d12', fg='white', insertbackground='white', relief='flat', font=('Consolas', 9)).pack(side='left', fill='x', expand=True)

        lib_list_wrap = tk.Frame(left_box, bg='#0d0d12')
        lib_list_wrap.pack(fill='both', expand=True)
        lib_scroll = tk.Scrollbar(lib_list_wrap, orient='vertical')
        self.lib_listbox = tk.Listbox(lib_list_wrap, height=16, bg='#0d0d12', fg='white', selectbackground='#00f2fe', selectforeground='#121218', font=('Consolas', 10), relief='flat', cursor='hand2', yscrollcommand=lib_scroll.set)
        lib_scroll.config(command=self.lib_listbox.yview)
        lib_scroll.pack(side='right', fill='y')
        self.lib_listbox.pack(side='left', fill='both', expand=True)
        self.lib_listbox.bind('<ButtonPress-1>', self.on_lib_drag_start)
        self.lib_listbox.bind('<ButtonRelease-1>', self.on_lib_drag_stop)
        self.lib_listbox.bind('<Double-Button-1>', lambda e: self.add_to_playlist())

        lib_btns = tk.Frame(left_box, bg='#1b1b26')
        lib_btns.pack(fill='x', pady=(4, 0))
        tk.Button(lib_btns, text='+ Listeye Ekle', bg='#2c2c3e', fg='white', font=('Arial', 8), relief='flat', command=self.add_to_playlist).pack(side='left', padx=2)
        tk.Button(lib_btns, text='Deck A Yükle', bg='#00f2fe', fg='#121218', font=('Arial', 8, 'bold'), relief='flat',
                  command=lambda: self.load_from_list(self.lib_listbox, self.library_files, 'A')).pack(side='right', padx=2)
        tk.Button(lib_btns, text='Deck B Yükle', bg='#ff4b2b', fg='#121218', font=('Arial', 8, 'bold'), relief='flat',
                  command=lambda: self.load_from_list(self.lib_listbox, self.library_files, 'B')).pack(side='right', padx=2)

        right_box = tk.LabelFrame(self.lists_frame, text='Aktif DJ Çalma Listesi (Sürükleyerek Sırala)', fg='#ff4b2b', bg='#1b1b26', font=('Arial', 9, 'bold'), padx=8, pady=4)
        self.lists_frame.add(right_box, minsize=300, stretch='always')

        play_search_row = tk.Frame(right_box, bg='#1b1b26')
        play_search_row.pack(fill='x', pady=(0, 4))
        tk.Label(play_search_row, text='Ara:', fg='#888', bg='#1b1b26', font=('Arial', 8, 'bold')).pack(side='left', padx=(0, 4))
        self.play_search_var = tk.StringVar()
        self.play_search_var.trace_add('write', lambda *a: self.filter_playlist())
        tk.Entry(play_search_row, textvariable=self.play_search_var, bg='#0d0d12', fg='white', insertbackground='white', relief='flat', font=('Consolas', 9)).pack(side='left', fill='x', expand=True)

        play_list_wrap = tk.Frame(right_box, bg='#0d0d12')
        play_list_wrap.pack(fill='both', expand=True)
        play_scroll = tk.Scrollbar(play_list_wrap, orient='vertical')
        self.play_listbox = tk.Listbox(play_list_wrap, height=16, bg='#0d0d12', fg='white', selectbackground='#ff4b2b', selectforeground='#121218', font=('Consolas', 10), relief='flat', cursor='hand2', yscrollcommand=play_scroll.set)
        play_scroll.config(command=self.play_listbox.yview)
        play_scroll.pack(side='right', fill='y')
        self.play_listbox.pack(side='left', fill='both', expand=True)
        self.play_listbox.bind('<ButtonPress-1>', self.on_play_drag_start)
        self.play_listbox.bind('<B1-Motion>', self.on_play_drag_motion)
        self.play_listbox.bind('<ButtonRelease-1>', self.on_play_drag_stop)

        play_btns = tk.Frame(right_box, bg='#1b1b26')
        play_btns.pack(fill='x', pady=(4, 0))
        tk.Button(play_btns, text='Listeden Çıkar', bg='#2c2c3e', fg='white', font=('Arial', 8), relief='flat', command=self.remove_from_playlist).pack(side='left', padx=2)
        tk.Button(play_btns, text='Deck A Yükle', bg='#00f2fe', fg='#121218', font=('Arial', 8, 'bold'), relief='flat',
                  command=lambda: self.load_from_list(self.play_listbox, self.playlist_files, 'A')).pack(side='right', padx=2)
        tk.Button(play_btns, text='Deck B Yükle', bg='#ff4b2b', fg='#121218', font=('Arial', 8, 'bold'), relief='flat',
                  command=lambda: self.load_from_list(self.play_listbox, self.playlist_files, 'B')).pack(side='right', padx=2)

        default_music = os.path.expanduser('~/Müzik') if os.path.exists(os.path.expanduser('~/Müzik')) else os.path.expanduser('~/Music')
        if os.path.exists(default_music):
            self.populate_library(default_music)
        self.load_playlist_disk()

    def on_lib_drag_start(self, event):
        idx = self.lib_listbox.nearest(event.y)
        if idx >= 0:
            self.lib_listbox.selection_clear(0, tk.END)
            self.lib_listbox.selection_set(idx)
            self.dragged_track = self.lib_listbox.get(idx)
            self.root.config(cursor='fleur')
        else:
            self.dragged_track = None

    def get_drop_deck(self, x_root, y_root):
        w = self.root.winfo_containing(x_root, y_root)
        while w is not None:
            if w == getattr(self, 'deck_a_frame', None):
                return 'A'
            if w == getattr(self, 'deck_b_frame', None):
                return 'B'
            w = w.master
        return None

    def drop_track_to_deck(self, name, path, target):
        ui = self.ui_a if target == 'A' else self.ui_b
        deck = self.deck_a if target == 'A' else self.deck_b
        ui['lbl_title'].config(text='Yükleniyor...')
        self.root.update()
        deck.load_file(path)
        ui['lbl_title'].config(text=name[:28])
        ui['lbl_bpm'].config(text=f'{deck.bpm} BPM')
        self.draw_waveform(deck, ui['wave'], ui['color'])
        for b in ui['hc_btns']:
            b.set_active(False)

    def on_lib_drag_stop(self, event):
        self.root.config(cursor='')
        name = getattr(self, 'dragged_track', None)
        if name and name in self.library_files:
            target = self.get_drop_deck(event.x_root, event.y_root)
            if target in ('A', 'B'):
                self.drop_track_to_deck(name, self.library_files[name], target)
            else:
                widget_under = self.root.winfo_containing(event.x_root, event.y_root)
                if widget_under == self.play_listbox and name not in self.playlist_files:
                    self.playlist_files[name] = self.library_files[name]
                    self.play_listbox.insert(tk.END, name)
                    self.save_playlist_disk()
        self.dragged_track = None

    def on_play_drag_start(self, event):
        idx = self.play_listbox.nearest(event.y)
        if idx >= 0:
            self.play_drag_idx = idx
            self.play_drag_name = self.play_listbox.get(idx)
            self.root.config(cursor='fleur')
        else:
            self.play_drag_idx = None
            self.play_drag_name = None

    def on_play_drag_motion(self, event):
        widget_under = self.root.winfo_containing(event.x_root, event.y_root)
        if widget_under != self.play_listbox:
            return
        idx = self.play_listbox.nearest(event.y)
        if getattr(self, 'play_drag_idx', None) is not None and 0 <= idx < self.play_listbox.size() and idx != self.play_drag_idx:
            item = self.play_listbox.get(self.play_drag_idx)
            self.play_listbox.delete(self.play_drag_idx)
            self.play_listbox.insert(idx, item)
            self.play_listbox.selection_clear(0, tk.END)
            self.play_listbox.selection_set(idx)
            self.play_drag_idx = idx

    def on_play_drag_stop(self, event):
        self.root.config(cursor='')
        name = getattr(self, 'play_drag_name', None)
        target = self.get_drop_deck(event.x_root, event.y_root)
        if name and name in self.playlist_files and target in ('A', 'B'):
            self.drop_track_to_deck(name, self.playlist_files[name], target)
        elif getattr(self, 'play_drag_idx', None) is not None:
            new_order = {}
            for i in range(self.play_listbox.size()):
                n = self.play_listbox.get(i)
                if n in self.playlist_files:
                    new_order[n] = self.playlist_files[n]
            self.playlist_files = new_order
            self.save_playlist_disk()
        self.play_drag_idx = None
        self.play_drag_name = None

    def filter_library(self):
        q = self.lib_search_var.get().lower()
        self.lib_listbox.delete(0, tk.END)
        for name in self.library_files:
            if q in name.lower():
                self.lib_listbox.insert(tk.END, name)

    def filter_playlist(self):
        q = self.play_search_var.get().lower()
        self.play_listbox.delete(0, tk.END)
        for name in self.playlist_files:
            if q in name.lower():
                self.play_listbox.insert(tk.END, name)

    def scan_music_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self.populate_library(folder)

    def populate_library(self, folder):
        self.lib_listbox.delete(0, tk.END)
        self.library_files.clear()
        for root_dir, _, files in os.walk(folder):
            for f in sorted(files):
                if f.lower().endswith(('.mp3', '.wav', '.flac', '.ogg')):
                    full_path = os.path.join(root_dir, f)
                    self.library_files[f] = full_path
                    self.lib_listbox.insert(tk.END, f)

    def save_playlist_disk(self):
        try:
            with open(os.path.expanduser('~/.transitions_dj_playlist.json'), 'w', encoding='utf-8') as f:
                json.dump(self.playlist_files, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def load_playlist_disk(self):
        pf = os.path.expanduser('~/.transitions_dj_playlist.json')
        if os.path.exists(pf):
            try:
                with open(pf, 'r', encoding='utf-8') as f:
                    saved = json.load(f)
                for name, path in saved.items():
                    if os.path.exists(path):
                        self.playlist_files[name] = path
                        self.play_listbox.insert(tk.END, name)
            except Exception:
                pass

    def add_to_playlist(self):
        sel = self.lib_listbox.curselection()
        if not sel: return
        name = self.lib_listbox.get(sel[0])
        if name not in self.playlist_files:
            self.playlist_files[name] = self.library_files[name]
            self.play_listbox.insert(tk.END, name)
            self.save_playlist_disk()

    def remove_from_playlist(self):
        sel = self.play_listbox.curselection()
        if not sel: return
        name = self.play_listbox.get(sel[0])
        if name in self.playlist_files:
            del self.playlist_files[name]
        self.play_listbox.delete(sel[0])
        self.save_playlist_disk()

    def load_from_list(self, listbox, file_dict, target):
        sel = listbox.curselection()
        if not sel: return
        name = listbox.get(sel[0])
        path = file_dict.get(name)
        if not path: return
        ui = self.ui_a if target == 'A' else self.ui_b
        deck = self.deck_a if target == 'A' else self.deck_b
        self.switch_tab('studio')
        self.load_settings_disk()
        self.root.protocol('WM_DELETE_WINDOW', self.on_closing)
        self.root.after(150, self.load_layout_disk)
        ui['lbl_title'].config(text='Yükleniyor...')
        self.root.update()
        deck.load_file(path)
        ui['lbl_title'].config(text=name[:28])
        ui['lbl_bpm'].config(text=f'{deck.bpm} BPM')
        self.draw_waveform(deck, ui['wave'], ui['color'])

    def build_settings_tab(self, parent):
        tk.Label(parent, text='PROGRAM AYARLARI & TEMA ÖZELLEŞTİRME', fg='white', bg=self.current_theme['bg'], font=('Arial', 13, 'bold')).pack(anchor='w', pady=(0, 15))
        theme_box = tk.LabelFrame(parent, text='Görünüm Teması Seçin', fg='#00f2fe', bg='#1b1b26', font=('Arial', 10, 'bold'), padx=15, pady=15)
        theme_box.pack(fill='x', pady=10)
        for t_name, t_colors in THEMES.items():
            btn = tk.Button(theme_box, text=f'{t_name}', bg=t_colors['panel'], fg=t_colors['deck_a'], font=('Arial', 10, 'bold'),
                            width=18, pady=8, relief='flat', command=lambda n=t_name: self.apply_theme(n))
            btn.pack(side='left', padx=10)

        adj_box = tk.LabelFrame(parent, text='Auto-DJ Geçiş Süresi Ayarı', fg='#00e676', bg='#1b1b26', font=('Arial', 10, 'bold'), padx=15, pady=12)
        adj_box.pack(fill='x', pady=10)
        tk.Label(adj_box, text='Geçiş (Crossfade) Süresi (Saniye):', fg='white', bg='#1b1b26', font=('Arial', 9)).pack(side='left', padx=(0, 10))
        adj_scale = tk.Scale(adj_box, from_=2, to=20, resolution=1, orient='horizontal', length=260, bg='#1b1b26', fg='#00e676', highlightthickness=0, troughcolor='#0d0d12',
                             command=lambda v: setattr(self, 'autodj_fade_sec', float(v)))
        adj_scale.set(8)
        adj_scale.pack(side='left')

        tempo_box = tk.LabelFrame(parent, text='Tempo (Pitch) Sürgü Aralığı Ayarı', fg='#00f2fe', bg='#1b1b26', font=('Arial', 10, 'bold'), padx=15, pady=12)
        tempo_box.pack(fill='x', pady=10)
        
        tk.Label(tempo_box, text='Alt Sınır (%):', fg='white', bg='#1b1b26', font=('Arial', 9)).pack(side='left', padx=(0, 5))
        self.min_tempo_scale = tk.Scale(tempo_box, from_=50, to=99, resolution=1, orient='horizontal', length=160, bg='#1b1b26', fg='#ff4b2b', highlightthickness=0, troughcolor='#0d0d12',
                                        command=lambda v: self.update_tempo_limits())
        self.min_tempo_scale.set(88)
        self.min_tempo_scale.pack(side='left', padx=(0, 20))

        tk.Label(tempo_box, text='Üst Sınır (%):', fg='white', bg='#1b1b26', font=('Arial', 9)).pack(side='left', padx=(0, 5))
        self.max_tempo_scale = tk.Scale(tempo_box, from_=101, to=150, resolution=1, orient='horizontal', length=160, bg='#1b1b26', fg='#00f2fe', highlightthickness=0, troughcolor='#0d0d12',
                                        command=lambda v: self.update_tempo_limits())
        self.max_tempo_scale.set(115)
        self.max_tempo_scale.pack(side='left')

        info_box = tk.LabelFrame(parent, text='Ses Motoru & Kısayol Bilgileri', fg='#ccc', bg='#1b1b26', font=('Arial', 10, 'bold'), padx=15, pady=15)
        info_box.pack(fill='x', pady=15)
        tk.Label(info_box, text='• Örnekleme Hızı: 48000 Hz Stereo\n• Kayıt Formatı: WAV (Masaüstüne Kaydedilir)\n• Kısayollar: [A] Deck A  |  [L] Deck B  |  [Sol/Sağ Ok] Crossfader  |  [Space] Tümü Durdur',
                 fg='#aaa', bg='#1b1b26', justify='left', font=('Consolas', 10)).pack(anchor='w')
        tk.Label(info_box, text='• Geliştirici & Proje Sahibi: Oğuz Ertürk  |  Tel: +90 539 975 13 86  |  Bursa, Türkiye  |  Sürüm: 1.5.5', fg='#00f2fe', bg='#1b1b26', justify='left', font=('Consolas', 10, 'bold')).pack(anchor='w', pady=(8, 0))

    def update_tempo_limits(self):
        if not hasattr(self, 'min_tempo_scale') or not hasattr(self, 'max_tempo_scale'):
            return
        self.tempo_min = round(self.min_tempo_scale.get() / 100.0, 2)
        self.tempo_max = round(self.max_tempo_scale.get() / 100.0, 2)
        for ui in [self.ui_a, self.ui_b]:
            sl = ui['pitch_slider']
            sl.config(from_=self.tempo_max, to=self.tempo_min)
            cur = sl.get()
            clamped = max(self.tempo_min, min(self.tempo_max, cur))
            if clamped != cur:
                sl.set(clamped)

    def save_settings_disk(self, theme_name):
        try:
            with open(os.path.expanduser('~/.transitions_dj_settings.json'), 'w', encoding='utf-8') as f:
                json.dump({'theme': theme_name}, f)
        except Exception:
            pass

    def load_settings_disk(self):
        sf_path = os.path.expanduser('~/.transitions_dj_settings.json')
        if os.path.exists(sf_path):
            try:
                with open(sf_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                t_name = data.get('theme')
                if t_name in THEMES:
                    self.apply_theme(t_name, silent=True)
            except Exception:
                pass

    def _recolor_tree(self, widget, t):
        cls = widget.winfo_class()
        try:
            if cls in ('Frame', 'Labelframe'):
                old_bg = str(widget.cget('bg'))
                if old_bg in ('#121218', '#191c24', '#e4e8f0'):
                    widget.configure(bg=t['bg'])
                elif old_bg in ('#16161f', '#1e222d', '#dce1eb'):
                    widget.configure(bg=t['mixer'])
                elif old_bg in ('#0d0d12', '#0b0e14', '#ffffff'):
                    widget.configure(bg=t['box'])
                else:
                    widget.configure(bg=t['panel'])
                if cls == 'Labelframe':
                    widget.configure(fg=t['deck_a'])
            elif cls == 'Label':
                p_bg = widget.master.cget('bg')
                widget.configure(bg=p_bg)
                cur_fg = str(widget.cget('fg'))
                if cur_fg in ('#ffffff', '#e6ffe6', '#1e293b', '#ccc'):
                    widget.configure(fg=t['text'])
                elif cur_fg in ('#aaaaaa', '#aaa', '#8fbc8f', '#475569', '#888'):
                    widget.configure(fg=t['subtext'])
            elif cls == 'Listbox':
                widget.configure(bg=t['box'], fg=t['text'], selectbackground=t['deck_a'], selectforeground='#121218')
            elif cls == 'Entry':
                widget.configure(bg=t['box'], fg=t['text'], insertbackground=t['text'])
            elif cls == 'Scale':
                p_bg = widget.master.cget('bg')
                widget.configure(bg=p_bg, troughcolor=t['box'])
            elif isinstance(widget, RoundButton):
                widget.configure(bg=widget.master.cget('bg'))
                if widget.text in ('YÜKLE', 'CUE', 'SYNC', 'KEY', 'C1', 'C2', 'C3', 'C4'):
                    widget.fill_color = t['mixer']
                    widget.text_color = t['text']
                widget.draw()
            elif isinstance(widget, RotaryKnob):
                widget.configure(bg=widget.master.cget('bg'))
                widget.draw()
        except Exception:
            pass
        for child in widget.winfo_children():
            self._recolor_tree(child, t)

    def apply_theme(self, theme_name, silent=False):
        t = THEMES[theme_name]
        self.current_theme = t
        self.root.configure(bg=t['bg'])
        self._recolor_tree(self.root, t)
        self.ui_a['color'] = t['deck_a']
        self.ui_b['color'] = t['deck_b']
        self.ui_a['wave'].configure(bg=t['box'])
        self.ui_a['mini_eq'].configure(bg=t['box'])
        self.ui_b['mini_eq'].configure(bg=t['box'])
        self.ui_b['wave'].configure(bg=t['box'])
        self.vu_canvas.configure(bg=t['box'])
        self.scroll_wave_a.configure(bg=t['box'])
        self.scroll_wave_b.configure(bg=t['box'])
        self.ui_a['lbl_bpm'].config(fg=t['deck_a'])
        self.ui_b['lbl_bpm'].config(fg=t['deck_b'])
        self.ui_a['btn_play'].color = t['deck_a']
        self.ui_a['btn_play'].fill_color = t['deck_a']
        self.ui_a['btn_play'].draw()
        self.ui_b['btn_play'].color = t['deck_b']
        self.ui_b['btn_play'].fill_color = t['deck_b']
        self.ui_b['btn_play'].draw()
        if self.deck_a.data is not None: self.draw_waveform(self.deck_a, self.ui_a['wave'], t['deck_a'])
        if self.deck_b.data is not None: self.draw_waveform(self.deck_b, self.ui_b['wave'], t['deck_b'])
        self.save_settings_disk(theme_name)
        if not silent:
            messagebox.showinfo('Tema Güncellendi', f'{theme_name} teması aktif edildi!')


    def seek_track(self, event, deck, canvas):
        if deck.data is None or len(deck.data) == 0: return
        w = canvas.winfo_width() or 320
        deck.pos = max(0.0, min(1.0, event.x / w)) * (len(deck.data) - 1)
        deck.ola_stream = np.zeros((0, 2), dtype='float32'); deck.ola_overlap = np.zeros((0, 2), dtype='float32')

    def sync_decks(self, source_deck, target_deck):
        if source_deck.data is None or target_deck.data is None: return
        target_bpm = target_deck.bpm * target_deck.pitch
        new_pitch = max(self.tempo_min, min(self.tempo_max, target_bpm / source_deck.bpm))
        source_deck.pitch = new_pitch
        source_ui = self.ui_a if source_deck == self.deck_a else self.ui_b
        source_ui['pitch_slider'].set(round(new_pitch, 2))
        self.set_pitch(source_deck, new_pitch, source_ui['lbl_bpm'])


    def create_deck_ui(self, parent, deck, title, accent_color, side):
        frame = tk.Frame(parent, bg='#1b1b26', padx=8, pady=4)
        if isinstance(parent, tk.PanedWindow):
            parent.add(frame, minsize=340, stretch='always')
        else:
            frame.pack(side=side, fill='both', expand=True, padx=4)
        if side == 'left':
            self.deck_a_frame = frame
        else:
            self.deck_b_frame = frame
        top_row = tk.Frame(frame, bg='#1b1b26')
        top_row.pack(fill='x')
        lbl_title = tk.Label(top_row, text=f'{title}: Parça Yüklenmedi', fg='white', bg='#1b1b26', font=('Arial', 9, 'bold'), anchor='w')
        lbl_title.pack(side='left')
        lbl_bpm = tk.Label(top_row, text='120.0 BPM', fg=accent_color, bg='#1b1b26', font=('Consolas', 10, 'bold'))
        lbl_bpm.pack(side='right')

        time_row = tk.Frame(frame, bg='#1b1b26')
        time_row.pack(fill='x')
        lbl_elapsed = tk.Label(time_row, text='00:00', fg='#aaa', bg='#1b1b26', font=('Consolas', 8))
        lbl_elapsed.pack(side='left')
        lbl_remain = tk.Label(time_row, text='-00:00', fg='#aaa', bg='#1b1b26', font=('Consolas', 8))
        lbl_remain.pack(side='right')

        wave_canvas = tk.Canvas(frame, height=26, bg='#0d0d12', highlightthickness=1, highlightbackground='#2e2e3e', cursor='hand2')
        wave_canvas.pack(fill='x', pady=3)
        wave_canvas.bind('<Button-1>', lambda e, d=deck, c=wave_canvas: self.seek_track(e, d, c))
        wave_canvas.bind('<B1-Motion>', lambda e, d=deck, c=wave_canvas: self.seek_track(e, d, c))

        mid_row = tk.Frame(frame, bg='#1b1b26')
        mid_row.pack(fill='both', expand=True, pady=2)
        platter = tk.Canvas(mid_row, width=78, height=78, bg='#1b1b26', highlightthickness=0, cursor='hand2')
        platter.pack(side='left', padx=15)
        platter.bind('<ButtonPress-1>', lambda e, d=deck, p=platter: self.on_platter_press(e, d, p))
        platter.bind('<B1-Motion>', lambda e, d=deck, p=platter: self.on_platter_drag(e, d, p))
        platter.bind('<ButtonRelease-1>', lambda e, d=deck: self.on_platter_release(e, d))
        mini_eq = tk.Canvas(mid_row, width=115, height=76, bg='#0d0d12', highlightthickness=1, highlightbackground='#2e2e3e')
        mini_eq.pack(side='left', padx=6)
        pitch_frame = tk.Frame(mid_row, bg='#1b1b26')
        pitch_frame.pack(side='right', fill='y', padx=10)
        tk.Label(pitch_frame, text='TEMPO', fg='#aaa', bg='#1b1b26', font=('Arial', 7)).pack()
        pitch_slider = tk.Scale(pitch_frame, from_=self.tempo_max, to=self.tempo_min, resolution=0.01, orient='vertical', length=62,
                                bg='#1b1b26', fg=accent_color, highlightthickness=0, troughcolor='#0d0d12',
                                command=lambda val: self.set_pitch(deck, float(val), lbl_bpm))
        pitch_slider.set(1.0)
        pitch_slider.pack()
        pitch_slider.bind('<Button-3>', lambda e, s=pitch_slider, d=deck, l=lbl_bpm: (s.set(1.0), self.set_pitch(d, 1.0, l)))
        btn_key = RoundButton(pitch_frame, 'KEY', '#00f2fe', lambda: None, size=26)
        btn_key.command = lambda d=deck, b=btn_key: self.toggle_key_lock(d, b)
        btn_key.set_active(True, '#00f2fe', '#121218')
        btn_key.pack(pady=(3, 0))

        hc_row = tk.Frame(frame, bg='#1b1b26')
        hc_row.pack(pady=(2, 1))
        hc_btns = []
        for i in range(4):
            hb = RoundButton(hc_row, f'C{i+1}', '#00e676', lambda idx=i: None, size=25)
            hb.command = lambda idx=i, b=hb: self.trigger_hot_cue(deck, idx, b)
            hb.bind('<Button-3>', lambda e, idx=i, b=hb: self.clear_hot_cue(deck, idx, b))
            hb.pack(side='left', padx=6)
            hc_btns.append(hb)

        btn_row = tk.Frame(frame, bg='#1b1b26')
        btn_row.pack(pady=2)
        RoundButton(btn_row, 'YÜKLE', '#7f849c', lambda: self.load_track(deck, lbl_title, lbl_bpm, wave_canvas), size=32).pack(side='left', padx=3)
        RoundButton(btn_row, 'SİL', '#ff4b2b', lambda: self.eject_track(deck, lbl_title, lbl_bpm, wave_canvas, pitch_slider), size=32).pack(side='left', padx=3)
        btn_play = RoundButton(btn_row, 'PLAY', accent_color, lambda: self.toggle_play(deck), size=38, fill_color=accent_color, text_color='#121218')
        btn_play.pack(side='left', padx=5)
        RoundButton(btn_row, 'CUE', '#ff9f43', lambda: self.trigger_cue(deck), size=32).pack(side='left', padx=5)
        other_deck = self.deck_b if deck == self.deck_a else self.deck_a
        RoundButton(btn_row, 'SYNC', '#a29bfe', lambda: self.sync_decks(deck, other_deck), size=32).pack(side='left', padx=5)

        return {
            'platter': platter, 'mini_eq': mini_eq, 'mini_peaks': [0.0]*12, 'wave': wave_canvas, 'color': accent_color, 'deck': deck, 'lbl_title': lbl_title,
            'lbl_elapsed': lbl_elapsed, 'lbl_remain': lbl_remain, 'lbl_bpm': lbl_bpm, 'pitch_slider': pitch_slider, 'btn_play': btn_play, 'hc_btns': hc_btns
        }

    def create_mixer_ui(self, parent):
        mixer = tk.Frame(parent, bg='#16161f', width=220, padx=6, pady=4)
        if isinstance(parent, tk.PanedWindow):
            parent.add(mixer, minsize=195, stretch='never')
        else:
            mixer.pack(side='left', fill='y', padx=4)
        tk.Label(mixer, text='MIXER, EQ & VU', fg='#ccc', bg='#16161f', font=('Arial', 9, 'bold')).pack(pady=(0, 3))
        eq_container = tk.Frame(mixer, bg='#16161f')
        eq_container.pack(fill='x')

        col_a = tk.Frame(eq_container, bg='#16161f')
        col_a.pack(side='left', padx=5)
        for band, attr in [('HIGH', 'eq_high'), ('MID', 'eq_mid'), ('LOW', 'eq_low')]:
            k = RotaryKnob(col_a, band, 0.0, 2.0, 1.0, '#00f2fe', lambda v, d=self.deck_a, a=attr: setattr(d, a, float(v)), size=30)
            k.pack(pady=1)
        vol_a = RotaryKnob(col_a, 'VOL A', 0.0, 1.0, 0.8, '#00f2fe', lambda v: setattr(self.deck_a, 'volume', float(v)), size=28)
        vol_a.pack(pady=(3, 0))

        vu_frame = tk.Frame(eq_container, bg='#0d0d12', padx=3, pady=3)
        vu_frame.pack(side='left', padx=6, fill='y')
        tk.Label(vu_frame, text='A  B', fg='#888', bg='#0d0d12', font=('Consolas', 7, 'bold')).pack()
        self.vu_canvas = tk.Canvas(vu_frame, width=26, height=136, bg='#0a0a0f', highlightthickness=0)
        self.vu_canvas.pack(pady=2)

        col_b = tk.Frame(eq_container, bg='#16161f')
        col_b.pack(side='right', padx=5)
        for band, attr in [('HIGH', 'eq_high'), ('MID', 'eq_mid'), ('LOW', 'eq_low')]:
            k = RotaryKnob(col_b, band, 0.0, 2.0, 1.0, '#ff4b2b', lambda v, d=self.deck_b, a=attr: setattr(d, a, float(v)), size=30)
            k.pack(pady=1)
        vol_b = RotaryKnob(col_b, 'VOL B', 0.0, 1.0, 0.8, '#ff4b2b', lambda v: setattr(self.deck_b, 'volume', float(v)), size=28)
        vol_b.pack(pady=(3, 0))

        tk.Label(mixer, text='CROSSFADER', fg='#aaa', bg='#16161f', font=('Arial', 7, 'bold')).pack(pady=(4, 1))
        self.cf_slider = tk.Scale(mixer, from_=-1.0, to=1.0, resolution=0.02, orient='horizontal', length=185, showvalue=0,
                                  bg='#16161f', troughcolor='#0d0d12', highlightthickness=0,
                                  command=lambda v: setattr(self, 'crossfader_val', float(v)))
        self.cf_slider.set(0.0)
        self.cf_slider.pack()
        fx_row = tk.Frame(mixer, bg='#16161f')
        fx_row.pack(pady=(4, 0))
        RotaryKnob(fx_row, 'ECHO', 0.0, 1.0, 0.0, '#a29bfe', lambda v: setattr(self, 'fx_echo', float(v)), size=28).pack(side='left', padx=12)
        RotaryKnob(fx_row, 'FILTER', 0.0, 1.0, 0.0, '#ff9f43', lambda v: setattr(self, 'fx_filter', float(v)), size=28).pack(side='right', padx=12)

    def eject_track(self, deck, lbl_title, lbl_bpm, wave_canvas, pitch_slider):
        deck.playing = False
        deck.data = None
        deck.pos = 0.0
        deck.cue_point = 0.0
        deck.hot_cues = [None, None, None, None]
        deck.pitch = 1.0
        deck.current_level = 0.0
        if hasattr(deck, 'ola_stream'):
            deck.ola_stream = np.zeros((0, 2), dtype='float32')
            deck.ola_overlap = np.zeros((0, 2), dtype='float32')
        pitch_slider.set(1.0)
        title = 'DECK A' if deck == self.deck_a else 'DECK B'
        lbl_title.config(text=f'{title}: Parça Yüklenmedi')
        lbl_bpm.config(text='120.0 BPM')
        wave_canvas.delete('all')
        ui_ref = self.ui_a if deck == self.deck_a else self.ui_b
        ui_ref['lbl_elapsed'].config(text='00:00')
        ui_ref['lbl_remain'].config(text='-00:00')
        for b in ui_ref['hc_btns']:
            b.set_active(False)

    def load_track(self, deck, lbl_title, lbl_bpm, wave_canvas):
        path = filedialog.askopenfilename(filetypes=[('Ses Dosyaları', '*.mp3 *.wav *.flac *.ogg')])
        if not path: return
        lbl_title.config(text='Yükleniyor...')
        self.root.update()
        deck.load_file(path)
        name = os.path.basename(path)
        lbl_title.config(text=name[:28])
        lbl_bpm.config(text=f'{deck.bpm} BPM')
        color = self.ui_a['color'] if deck == self.deck_a else self.ui_b['color']
        self.draw_waveform(deck, wave_canvas, color)
        ui_ref = self.ui_a if deck == self.deck_a else self.ui_b
        for b in ui_ref['hc_btns']: b.set_active(False)
        if name not in self.playlist_files:
            self.playlist_files[name] = path
            self.play_listbox.insert(tk.END, name)
            self.save_playlist_disk()

    def draw_waveform(self, deck, canvas, color):
        canvas.delete('all')
        if deck.data is None: return
        w = canvas.winfo_width() or 320
        h = 26
        mono = np.mean(deck.data, axis=1)
        step = max(1, len(mono) // w)
        samples = [np.max(np.abs(mono[i:i+step])) for i in range(0, len(mono), step)][:w]
        max_val = max(samples) if max(samples) > 0 else 1.0
        for x, val in enumerate(samples):
            bar_h = (val / max_val) * (h * 0.85)
            canvas.create_line(x, (h - bar_h)/2, x, (h + bar_h)/2, fill=color)

    def _run_rubberband(self, audio_arr, rate):
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as fi, tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as fo:
            in_p, out_p = fi.name, fo.name
        try:
            sf.write(in_p, audio_arr, self.sr)
            r = max(0.5, min(2.0, float(rate)))
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', in_p, '-filter:a', f'atempo={r:.6f}', out_p], check=True)
            out_data, _ = sf.read(out_p, dtype='float32')
            if out_data.ndim == 1:
                out_data = np.column_stack((out_data, out_data))
            return out_data
        finally:
            if os.path.exists(in_p): os.remove(in_p)
            if os.path.exists(out_p): os.remove(out_p)

    def update_keylock_buffer(self, deck, rate):
        if deck.data is None or not deck.key_lock or abs(rate - 1.0) <= 0.002:
            deck.kl_data = None
            deck.kl_rate = 1.0
            return
        if deck.kl_busy:
            deck.kl_req_rate = rate
            return
        def job(r):
            deck.kl_busy = True
            deck.kl_req_rate = None
            try:
                # 1. Aninda tepki icin calinan bolgeden sonraki 12 saniyeyi hizlica isle
                cur = int(deck.pos)
                fast_end = min(len(deck.data), cur + self.sr * 12)
                if fast_end > cur + 2048:
                    fast_chunk = self._run_rubberband(deck.data[cur:fast_end], r)
                    est_len = int(len(deck.data) / r) + len(fast_chunk) + 4096
                    temp_full = np.zeros((est_len, 2), dtype='float32')
                    s_pos = int(cur / r)
                    end_idx = min(len(temp_full), s_pos + len(fast_chunk))
                    temp_full[s_pos:end_idx] = fast_chunk[:end_idx - s_pos]
                    deck.kl_data = temp_full
                    deck.kl_rate = r

                # 2. Tum sarkiyi FFmpeg atempo ile tamamla
                full_stretched = self._run_rubberband(deck.data, r)
                if abs(deck.pitch - r) < 0.03:
                    deck.kl_data = full_stretched
                    deck.kl_rate = r
            except Exception as e:
                print('RubberBand Hata:', e)
            finally:
                deck.kl_busy = False
                if deck.kl_req_rate is not None and abs(deck.kl_req_rate - r) > 0.002:
                    nxt = deck.kl_req_rate
                    self.root.after(10, lambda: self.update_keylock_buffer(deck, nxt))
        threading.Thread(target=job, args=(rate,), daemon=True).start()

    def set_pitch(self, deck, val, lbl_bpm):
        deck.pitch = val
        tag = ' [KEY]' if (deck.key_lock and abs(val - 1.0) > 0.002) else ''
        lbl_bpm.config(text=f'{round(deck.bpm * val, 1)} BPM{tag}')
        if deck.key_lock:
            t_name = 't_kl_a' if deck == self.deck_a else 't_kl_b'
            old_t = getattr(self, t_name, None)
            if old_t:
                self.root.after_cancel(old_t)
            setattr(self, t_name, self.root.after(30, lambda d=deck, v=val: self.update_keylock_buffer(d, v)))

    def toggle_play(self, deck):
        if deck.data is not None: deck.playing = not deck.playing

    def trigger_sfx(self, sfx_type):
        sr = self.sr
        if sfx_type == 'HORN':
            t = np.linspace(0, 0.55, int(sr * 0.55), False)
            sig = 0.35 * (np.sin(2 * np.pi * 440 * t) + 0.7 * np.sin(2 * np.pi * 554.37 * t) + 0.5 * np.sin(2 * np.pi * 659.25 * t))
            env = np.minimum(1.0, t * 40) * np.exp(-t * 2.5)
        elif sfx_type == 'SIREN':
            t = np.linspace(0, 0.85, int(sr * 0.85), False)
            freq = 750 + 350 * np.sin(2 * np.pi * 6 * t)
            sig = 0.32 * np.sin(2 * np.pi * np.cumsum(freq) / sr)
            env = np.minimum(1.0, t * 30) * np.minimum(1.0, (0.85 - t) * 20)
        elif sfx_type == 'LASER':
            t = np.linspace(0, 0.35, int(sr * 0.35), False)
            freq = 1800 * np.exp(-t * 9.0) + 120
            sig = 0.38 * np.sin(2 * np.pi * np.cumsum(freq) / sr)
            env = np.exp(-t * 6.0)
        else:  # DROP
            t = np.linspace(0, 0.75, int(sr * 0.75), False)
            freq = 130 * np.exp(-t * 4.5) + 38
            sig = 0.55 * np.sin(2 * np.pi * np.cumsum(freq) / sr)
            env = np.minimum(1.0, t * 80) * np.exp(-t * 3.5)
        mono = (sig * env).astype('float32')
        stereo = np.column_stack((mono, mono))
        self.sfx_queue = stereo

    def trigger_hot_cue(self, deck, idx, btn):
        if deck.data is None: return
        if deck.hot_cues[idx] is None:
            deck.hot_cues[idx] = deck.pos
            btn.set_active(True, '#00e676', '#121218')
        else:
            deck.pos = deck.hot_cues[idx]
            deck.ola_stream = np.zeros((0, 2), dtype='float32'); deck.ola_overlap = np.zeros((0, 2), dtype='float32')
            if not deck.playing:
                deck.playing = True

    def clear_hot_cue(self, deck, idx, btn):
        deck.hot_cues[idx] = None
        btn.set_active(False)

    def toggle_key_lock(self, deck, btn):
        deck.key_lock = not deck.key_lock
        btn.set_active(deck.key_lock, '#00f2fe', '#121218')


    def trigger_cue(self, deck):
        if deck.data is not None:
            if not deck.playing: deck.cue_point = deck.pos
            else:
                deck.pos = deck.cue_point
                deck.ola_stream = np.zeros((0, 2), dtype='float32'); deck.ola_overlap = np.zeros((0, 2), dtype='float32')


    def draw_platter(self, canvas, angle, color):
        canvas.delete('all')
        cx, cy, r = 39, 39, 34
        canvas.create_oval(cx-r, cy-r, cx+r, cy+r, fill='#0d0d12', outline=color, width=2)
        canvas.create_oval(cx-23, cy-23, cx+23, cy+23, outline='#22222e', width=1)
        canvas.create_oval(cx-12, cy-12, cx+12, cy+12, outline='#22222e', width=1)
        rad = math.radians(angle)
        canvas.create_line(cx, cy, cx + r * 0.85 * math.cos(rad), cy + r * 0.85 * math.sin(rad), fill=color, width=2)
        canvas.create_oval(cx-7, cy-7, cx+7, cy+7, fill=color)
        canvas.create_oval(cx-3, cy-3, cx+3, cy+3, fill='#0d0d12')

    def draw_vu_meters(self):
        c = self.vu_canvas
        c.delete('all')
        num_leds = 22
        led_h = 3
        gap = 3
        cf = self.crossfader_val
        lvl_a = self.deck_a.current_level * (1.0 if cf <= 0 else (1.0 - cf))
        lvl_b = self.deck_b.current_level * (1.0 if cf >= 0 else (1.0 + cf))

        for ch_idx, lvl in enumerate([lvl_a, lvl_b]):
            x1 = 3 if ch_idx == 0 else 15
            x2 = x1 + 8
            lit_leds = int(lvl * num_leds)
            for i in range(num_leds):
                y2 = 134 - i * (led_h + gap)
                y1 = y2 - led_h
                if i < lit_leds:
                    color = '#00e676' if i < 14 else ('#ffea00' if i < 19 else '#ff1744')
                else:
                    color = '#161620'
                c.create_rectangle(x1, y1, x2, y2, fill=color, outline='')


    def fmt_time(self, seconds):
        s = max(0, int(seconds))
        return f'{s // 60:02d}:{s % 60:02d}'

    def adjust_wave_zoom(self, delta):
        self.wave_zoom_sec = max(1.5, min(15.0, round(self.wave_zoom_sec + delta, 1)))

    def draw_scrolling_waves(self):
        for deck, canvas, color, tag in [
            (self.deck_a, self.scroll_wave_a, self.ui_a['color'], 'DECK A'),
            (self.deck_b, self.scroll_wave_b, self.ui_b['color'], 'DECK B')
        ]:
            canvas.delete('all')
            w = canvas.winfo_width() or 1100
            h = 28
            mid_y = h / 2
            canvas.create_line(0, mid_y, w, mid_y, fill='#1e1e2e', width=1)
            if deck.data is None or len(deck.data) == 0:
                canvas.create_text(35, mid_y, text=tag, fill='#555', font=('Consolas', 8, 'bold'))
                continue

            total = len(deck.data)
            win_samples = int(self.sr * self.wave_zoom_sec)
            start_s = int(deck.pos - win_samples)
            end_s = int(deck.pos + win_samples)
            span = max(1, end_s - start_s)

            # Beat (Vurus) Izgara Cizgileri (BPM tabanli)
            eff_bpm = max(40.0, deck.bpm)
            beat_samples = (60.0 / eff_bpm) * self.sr
            first_beat = int(max(0, start_s) // beat_samples)
            last_beat = int(min(total, end_s) // beat_samples) + 1
            for b_idx in range(first_beat, last_beat):
                b_pos = b_idx * beat_samples
                if start_s <= b_pos <= end_s:
                    bx = ((b_pos - start_s) / span) * w
                    is_bar = (b_idx % 4 == 0)
                    b_col = '#585b70' if is_bar else '#262636'
                    canvas.create_line(bx, 0, bx, h, fill=b_col, width=1)

            # Dalga formu cizimi
            step = max(1, span // w)
            for x in range(0, w, 2):
                s_idx = start_s + x * step
                if 0 <= s_idx < total - step:
                    seg = deck.data[s_idx:s_idx + step]
                    amp = float(np.max(np.abs(seg)))
                    bh = amp * (h * 0.85)
                    canvas.create_line(x, mid_y - bh / 2, x, mid_y + bh / 2, fill=color, width=2)

            # Hot Cue isaretleri
            hc_colors = ['#00e676', '#00f2fe', '#ffea00', '#ff4b2b']
            for idx, hc_pos in enumerate(deck.hot_cues):
                if hc_pos is not None and start_s <= hc_pos <= end_s:
                    hx = ((hc_pos - start_s) / span) * w
                    canvas.create_line(hx, 0, hx, h, fill=hc_colors[idx], width=2)

            # Merkezdeki sabit oynatma ignesi ve zoom etiketi
            cx = w / 2
            canvas.create_line(cx, 0, cx, h, fill='#ffffff', width=2)
            canvas.create_text(32, 8, text=tag, fill=color, font=('Consolas', 7, 'bold'))
            if tag == 'DECK A':
                canvas.create_text(w - 36, 8, text=f'±{self.wave_zoom_sec:.1f}s', fill='#7f849c', font=('Consolas', 7))


    def show_about(self):
        nl = chr(10)
        msg = (
            f"SAHNE DJ - Complete Studio (v1.5.5){nl}{nl}"
            f"Geliştirici & Proje Sahibi: Oğuz Ertürk{nl}"
            f"Tel: +90 539 975 13 86{nl}"
            f"Konum: Bursa, Türkiye{nl}"
            f"© 2026 Oğuz Ertürk. Tüm hakları saklıdır."
        )
        messagebox.showinfo("Hakkında - Sahne DJ", msg)

    def draw_mini_eq(self, ui):
        c = ui['mini_eq']
        c.delete('all')
        w, h = 115, 76
        deck = ui['deck']
        color = ui['color']
        num_bars = 12
        peaks = ui['mini_peaks']
        chunk = getattr(deck, 'last_chunk', None)
        if chunk is not None and deck.playing and len(chunk) > 0:
            mono = np.mean(chunk, axis=1)
            fft_vals = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
            bins = np.logspace(1, np.log10(max(2, len(fft_vals) - 1)), num_bars + 1, dtype=int)
        else:
            fft_vals = None
        gap = 2
        bar_w = (w - (num_bars + 1) * gap) / num_bars
        for i in range(num_bars):
            if fft_vals is not None:
                s_idx, e_idx = bins[i], max(bins[i] + 1, bins[i+1])
                mag = min(1.0, float(np.mean(fft_vals[s_idx:e_idx])) * (0.06 + i * 0.015))
            else:
                mag = 0.0
            peaks[i] = mag if mag > peaks[i] else max(0.0, peaks[i] - 0.04)
            x1 = gap + i * (bar_w + gap)
            x2 = x1 + bar_w
            bh = mag * (h - 8)
            if bh > 1:
                c.create_rectangle(x1, h - 3 - bh, x2, h - 3, fill=color, outline='')
            ph = peaks[i] * (h - 8)
            if ph > 1:
                py = h - 3 - ph
                c.create_rectangle(x1, py - 2, x2, py, fill='#ffffff', outline='')

    def update_visuals(self):
        if self.deck_a.playing: self.angle_a = (self.angle_a + 6 * self.deck_a.pitch) % 360
        if self.deck_b.playing: self.angle_b = (self.angle_b + 6 * self.deck_b.pitch) % 360
        self.draw_platter(self.ui_a['platter'], self.angle_a, self.ui_a['color'])
        self.draw_platter(self.ui_b['platter'], self.angle_b, self.ui_b['color'])
        self.draw_scrolling_waves()
        self.draw_vu_meters()
        self.draw_mini_eq(self.ui_a)
        self.draw_mini_eq(self.ui_b)
        for ui in [self.ui_a, self.ui_b]:
            deck = ui['deck']
            canvas = ui['wave']
            canvas.delete('playhead')
            if deck.data is not None and len(deck.data) > 0:
                w = canvas.winfo_width() or 320
                hc_colors = ['#00e676', '#00f2fe', '#ffea00', '#ff4b2b']
                for idx, hc_pos in enumerate(deck.hot_cues):
                    if hc_pos is not None:
                        hx = (hc_pos / len(deck.data)) * w
                        canvas.create_line(hx, 0, hx, 26, fill=hc_colors[idx], width=2, tags='playhead')
                        canvas.create_text(hx + 7, 7, text=f'C{idx+1}', fill=hc_colors[idx], font=('Consolas', 7, 'bold'), tags='playhead')
                x = (deck.pos / len(deck.data)) * w
                canvas.create_line(x, 0, x, 26, fill='white', width=2, tags='playhead')
                ui['lbl_elapsed'].config(text=self.fmt_time(deck.pos / self.sr))
                ui['lbl_remain'].config(text=f'-{self.fmt_time((len(deck.data) - deck.pos) / self.sr)}')
        self.check_autodj()
        self.root.after(30, self.update_visuals)

if __name__ == '__main__':
    root = tk.Tk()
    app = TransitionsCloneApp(root)
    root.mainloop()
