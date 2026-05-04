import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, simpledialog
import time
import json
import os
from datetime import datetime
import hashlib
import numpy as np
from collections import defaultdict

class KeystrokeAuthenticator:
    """Класс для аутентификации по клавиатурному почерку (только английские символы)"""

    EN_DIGRAPHS = {
        'th': 1.5, 'he': 1.5, 'in': 1.4, 'er': 1.4, 'an': 1.3,
        're': 1.3, 'on': 1.3, 'at': 1.2, 'en': 1.2, 'nd': 1.2,
        'ti': 1.2, 'es': 1.2, 'or': 1.2, 'te': 1.2, 'ed': 1.1,
        'is': 1.1, 'it': 1.1, 'al': 1.1, 'ar': 1.1, 'st': 1.1,
        'to': 1.1, 'nt': 1.1, 'ng': 1.1, 'se': 1.1, 'ha': 1.1,
        'as': 1.0, 'ou': 1.0, 'io': 1.0, 'le': 1.0, 've': 1.0,
        'co': 1.0, 'me': 1.0, 'de': 1.0, 'hi': 1.0, 'ri': 1.0,
        'ro': 1.0, 'ic': 1.0, 'ne': 1.0, 'ea': 1.0, 'ra': 1.0
    }

    def __init__(self, data_path="keystroke_profiles.json"):
        self.data_path = data_path
        self.profiles = {}
        self.current_keystrokes = []
        self.last_key_time = None
        self.key_press_times = {}
        self.recording = False
        self.current_password = ""
        self.load_profiles()

    def load_profiles(self):
        if os.path.exists(self.data_path):
            try:
                with open(self.data_path, 'r', encoding='utf-8') as f:
                    self.profiles = json.load(f)
            except Exception as e:
                print(f"Ошибка загрузки: {e}")
                self.profiles = {}

    def save_profiles(self):
        try:
            with open(self.data_path, 'w', encoding='utf-8') as f:
                json.dump(self.profiles, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Ошибка сохранения: {e}")

    def start_recording(self, password=""):
        self.current_keystrokes = []
        self.last_key_time = None
        self.key_press_times = {}
        self.recording = True
        self.current_password = password

    def stop_recording(self):
        self.recording = False
        return self.current_keystrokes.copy()

    def record_key_press(self, key):
        if not self.recording or not key:
            return
        if len(key) == 1 and (key.isascii() or key in (' ', '.', ',', '!', '?', '-', '_', '=', '+',
                                                       '@', '#', '$', '%', '^', '&', '*', '(', ')',
                                                       '{', '}', '[', ']', '|', '\\', ':', ';', '"',
                                                       "'", '<', '>', '/', '`', '~')):
            current_time = time.time() * 1000
            self.key_press_times[key] = current_time

    def record_key_release(self, key):
        if not self.recording or not key:
            return
        if not (len(key) == 1 and (key.isascii() or key in (' ', '.', ',', '!', '?', '-', '_', '=', '+',
                                                            '@', '#', '$', '%', '^', '&', '*', '(', ')',
                                                            '{', '}', '[', ']', '|', '\\', ':', ';', '"',
                                                            "'", '<', '>', '/', '`', '~'))):
            return
        if key not in self.key_press_times:
            return

        current_time = time.time() * 1000
        press_time = self.key_press_times[key]
        dwell_time = current_time - press_time

        if dwell_time > 500:
            dwell_time = 500
        elif dwell_time < 5:
            dwell_time = 5

        if self.last_key_time is not None:
            flight_time = press_time - self.last_key_time
            if flight_time > 1500:
                flight_time = 1500
        else:
            flight_time = 0

        self.current_keystrokes.append({
            'key': key,
            'flight_time': flight_time,
            'dwell_time': dwell_time,
            'timestamp': current_time
        })

        self.last_key_time = current_time
        del self.key_press_times[key]
        self.current_password += key

    def _get_digraph_weight(self, pair):
        return self.EN_DIGRAPHS.get(pair.lower(), 1.0)

    def extract_features(self, keystrokes, password_hint=""):
        if len(keystrokes) < 2:
            return None

        flight_times = [k['flight_time'] for k in keystrokes[1:] if 0 < k['flight_time'] < 1500]
        dwell_times = [k['dwell_time'] for k in keystrokes if 5 < k['dwell_time'] < 500]

        if len(flight_times) < 1 or len(dwell_times) < 1:
            return None

        flight_times = np.array(flight_times)
        dwell_times = np.array(dwell_times)

        # Удаление выбросов
        if len(flight_times) > 3:
            q1, q3 = np.percentile(flight_times, [25, 75])
            iqr = q3 - q1
            mask = (flight_times >= q1 - 1.5 * iqr) & (flight_times <= q3 + 1.5 * iqr)
            flight_times = flight_times[mask]

        if len(dwell_times) > 3:
            q1, q3 = np.percentile(dwell_times, [25, 75])
            iqr = q3 - q1
            mask = (dwell_times >= q1 - 1.5 * iqr) & (dwell_times <= q3 + 1.5 * iqr)
            dwell_times = dwell_times[mask]

        if len(flight_times) < 1 or len(dwell_times) < 1:
            return None

        features = {
            'mean_flight': np.mean(flight_times),
            'std_flight': np.std(flight_times),
            'median_flight': np.median(flight_times),
            'min_flight': np.min(flight_times),
            'max_flight': np.max(flight_times),
            'mean_dwell': np.mean(dwell_times),
            'std_dwell': np.std(dwell_times),
            'median_dwell': np.median(dwell_times),
            'min_dwell': np.min(dwell_times),
            'max_dwell': np.max(dwell_times),
            'total_time': np.sum(flight_times) + np.sum(dwell_times),
            'num_keys': len(keystrokes),
            'language': 'en'
        }

        features['cv_flight'] = features['std_flight'] / (features['mean_flight'] + 1e-6)
        features['cv_dwell'] = features['std_dwell'] / (features['mean_dwell'] + 1e-6)

        # Пары клавиш
        key_pairs = defaultdict(lambda: {'flight': [], 'dwell': []})
        for i in range(1, len(keystrokes)):
            pair = keystrokes[i - 1]['key'] + keystrokes[i]['key']
            flight = keystrokes[i]['flight_time']
            dwell = keystrokes[i]['dwell_time']
            if 0 < flight < 1500:
                key_pairs[pair]['flight'].append(flight)
            if 5 < dwell < 500:
                key_pairs[pair]['dwell'].append(dwell)

        features['key_pairs'] = {}
        for pair, times in key_pairs.items():
            if len(times['flight']) >= 1 and len(times['dwell']) >= 1:
                weight = self._get_digraph_weight(pair)
                features['key_pairs'][pair] = {
                    'flight_mean': np.mean(times['flight']),
                    'flight_std': np.std(times['flight']) if len(times['flight']) > 1 else 0,
                    'dwell_mean': np.mean(times['dwell']),
                    'dwell_std': np.std(times['dwell']) if len(times['dwell']) > 1 else 0,
                    'weight': weight,
                    'count': len(times['flight'])
                }

        return features

    def calculate_similarity(self, f1, f2):
        """Раздельный расчет схожести по каждому критерию"""
        if not f1 or not f2:
            return 0, {}

        def calculate_match_percentage(v1, v2, tolerance=0.3):
            """Рассчитать процент совпадения двух значений"""
            if v1 == 0:
                return 100.0 if v2 == 0 else 50.0
            if v1 < 10:
                return 50.0
            diff = abs(v1 - v2) / v1
            if diff < tolerance:
                return 100.0
            elif diff < tolerance * 2:
                return 80.0
            elif diff < tolerance * 3:
                return 60.0
            elif diff < tolerance * 4:
                return 40.0
            elif diff < tolerance * 5:
                return 20.0
            else:
                return 0.0

        debug = {}

        # 1. СКОРОСТЬ ПЕЧАТИ (среднее время между нажатиями) - вес 25%
        flight_mean_match = calculate_match_percentage(f1['mean_flight'], f2['mean_flight'], 0.25)

        # 2. СТАБИЛЬНОСТЬ СКОРОСТИ (коэффициент вариации) - вес 10%
        flight_cv_match = calculate_match_percentage(f1['cv_flight'], f2['cv_flight'], 0.4)

        # 3. ВРЕМЯ УДЕРЖАНИЯ КЛАВИШ (среднее) - вес 30%
        dwell_mean_match = calculate_match_percentage(f1['mean_dwell'], f2['mean_dwell'], 0.25)

        # 4. СТАБИЛЬНОСТЬ УДЕРЖАНИЯ - вес 10%
        dwell_cv_match = calculate_match_percentage(f1['cv_dwell'], f2['cv_dwell'], 0.4)

        # 5. ДИГРАФЫ (пары клавиш) - вес 25%
        pairs1 = f1.get('key_pairs', {})
        pairs2 = f2.get('key_pairs', {})
        common = set(pairs1.keys()) & set(pairs2.keys())
        if len(common) < 3:
            return 0, {'Ошибка': 'Слишком мало совпадающих диграфов'}

        digraph_match = 0.0
        if common:
            pair_scores = []
            for p in common:
                data1 = pairs1[p]
                data2 = pairs2[p]
                # Совпадение по flight для пары
                flight_pair_match = calculate_match_percentage(
                    data1['flight_mean'], data2['flight_mean'], 0.35
                )
                # Совпадение по dwell для пары
                dwell_pair_match = calculate_match_percentage(
                    data1['dwell_mean'], data2['dwell_mean'], 0.35
                )
                # Среднее с учетом веса диграфа
                avg_pair_match = (flight_pair_match + dwell_pair_match) / 2
                weight = data1.get('weight', 1.0)
                pair_scores.append(avg_pair_match * weight)

            if pair_scores:
                coverage = len(common) / max(len(pairs1), 1)

                digraph_match = (sum(pair_scores) / len(pair_scores)) * coverage

        # Итоговый взвешенный счет
        weights = {
            'flight_mean': 0.15,
            'flight_cv': 0.05,
            'dwell_mean': 0.20,
            'dwell_cv': 0.05,
            'digraphs': 0.55
        }
        if flight_mean_match < 40:
            return 0, {'Ошибка': 'Слишком отличается скорость печати'}

        if dwell_mean_match < 50:
            return 0, {'Ошибка': 'Слишком отличается удержание клавиш'}

        if digraph_match < 50:
            return 0, {'Ошибка': 'Недостаточное совпадение диграфов'}

        total_score = (
                              flight_mean_match * weights['flight_mean'] +
                              flight_cv_match * weights['flight_cv'] +
                              dwell_mean_match * weights['dwell_mean'] +
                              dwell_cv_match * weights['dwell_cv'] +
                              digraph_match * weights['digraphs']
                      ) / 100.0

        debug['Скорость печати'] = f"{flight_mean_match:.1f}% ({f1['mean_flight']:.0f}→{f2['mean_flight']:.0f}мс)"
        debug['Стабильность скорости'] = f"{flight_cv_match:.1f}%"
        debug['Удержание клавиш'] = f"{dwell_mean_match:.1f}% ({f1['mean_dwell']:.0f}→{f2['mean_dwell']:.0f}мс)"
        debug['Стабильность удержания'] = f"{dwell_cv_match:.1f}%"
        debug['Диграфы'] = f"{digraph_match:.1f}% (совпадений: {len(common)})"

        return total_score, debug

    def enroll_user(self, username, password_hash, samples_needed=8):
        if username not in self.profiles:
            self.profiles[username] = {
                'password_hash': password_hash,
                'samples': [],
                'template': None,
                'enrollment_date': datetime.now().isoformat()
            }
            self.save_profiles()
        self.profiles[username]['samples'] = []
        return samples_needed

    def add_sample(self, username, keystrokes, password_hint=""):
        if username not in self.profiles:
            return False
        features = self.extract_features(keystrokes, password_hint)
        if features:
            self.profiles[username]['samples'].append(features)
            self.save_profiles()
            print(f"\n{'=' * 60}")
            print(f"[ОБРАЗЕЦ #{len(self.profiles[username]['samples'])}] Пользователь: {username}")
            print(f"{'=' * 60}")
            print(f"  Скорость печати: {features['mean_flight']:.1f}мс (±{features['std_flight']:.1f}мс)")
            print(f"  Удержание клавиш: {features['mean_dwell']:.1f}мс (±{features['std_dwell']:.1f}мс)")
            print(f"  Вариативность скорости: {features['cv_flight']:.3f}")
            print(f"  Вариативность удержания: {features['cv_dwell']:.3f}")
            if len(self.profiles[username]['samples']) >= 5:
                self._create_template(username)
                return True
        return False

    def _create_template(self, username):
        samples = self.profiles[username]['samples']
        if len(samples) < 5:
            return

        template = {}
        stat_keys = ['mean_flight', 'std_flight', 'median_flight', 'min_flight', 'max_flight',
                     'mean_dwell', 'std_dwell', 'median_dwell', 'min_dwell', 'max_dwell',
                     'cv_flight', 'cv_dwell', 'total_time']

        for key in stat_keys:
            values = [s[key] for s in samples if key in s]
            if values:
                template[key] = np.mean(values)

        template['language'] = 'en'

        # Усредняем пары клавиш
        all_pairs = defaultdict(lambda: {'flight_means': [], 'flight_stds': [],
                                         'dwell_means': [], 'dwell_stds': [], 'weights': []})
        for sample in samples:
            for pair, data in sample.get('key_pairs', {}).items():
                all_pairs[pair]['flight_means'].append(data['flight_mean'])
                all_pairs[pair]['flight_stds'].append(data['flight_std'])
                all_pairs[pair]['dwell_means'].append(data['dwell_mean'])
                all_pairs[pair]['dwell_stds'].append(data['dwell_std'])
                all_pairs[pair]['weights'].append(data.get('weight', 1.0))

        template['key_pairs'] = {}
        for pair, data in all_pairs.items():
            if data['flight_means']:
                template['key_pairs'][pair] = {
                    'flight_mean': np.mean(data['flight_means']),
                    'flight_std': np.mean(data['flight_stds']),
                    'dwell_mean': np.mean(data['dwell_means']),
                    'dwell_std': np.mean(data['dwell_stds']),
                    'weight': np.mean(data['weights'])
                }

        template['num_samples'] = len(samples)
        self.profiles[username]['template'] = template
        self.save_profiles()

        print(f"\n{'=' * 60}")
        print(f"[ШАБЛОН СОЗДАН] Пользователь: {username}")
        print(f"{'=' * 60}")
        print(f"  Образцов: {len(samples)}")
        print(f"  Эталонная скорость: {template['mean_flight']:.1f}мс")
        print(f"  Эталонное удержание: {template['mean_dwell']:.1f}мс")
        print(f"  Пар клавиш: {len(template['key_pairs'])}")

    def update_template(self, username, new_features, learning_rate=0.1):
        if username not in self.profiles or not self.profiles[username].get('template'):
            return
        template = self.profiles[username]['template']
        for key in ['mean_flight', 'std_flight', 'mean_dwell', 'std_dwell', 'cv_flight', 'cv_dwell']:
            if key in new_features and key in template:
                template[key] = (1 - learning_rate) * template[key] + learning_rate * new_features[key]
        self.save_profiles()

    def authenticate(self, username, input_keystrokes, password_hint="", threshold=0.7):
        if username not in self.profiles:
            return False, "Пользователь не зарегистрирован", {}

        profile = self.profiles[username]
        if not profile.get('template'):
            return False, "Эталон не создан", {}

        input_features = self.extract_features(input_keystrokes, password_hint)
        if not input_features:
            return False, "Недостаточно данных", {}

        similarity, debug_info = self.calculate_similarity(profile['template'], input_features)
        print(f"\n{'=' * 60}")
        print(f"[АУТЕНТИФИКАЦИЯ] Пользователь: {username}")
        print(f"{'=' * 60}")
        for key, value in debug_info.items():
            if key not in ['Итоговая схожесть', 'Порог']:
                print(f"  {key}: {value}")
        print(f"  {'=' * 40}")
        print(f"  ИТОГОВАЯ СХОЖЕСТЬ: {similarity:.1%}")
        print(f"  ПОРОГ: {threshold:.0%}")
        print(f"  РЕЗУЛЬТАТ: {'УСПЕШНО' if similarity >= threshold else 'ОТКАЗАНО'}")
        print(f"{'=' * 60}")

        debug_info['Итоговая схожесть'] = f"{similarity:.1%}"
        debug_info['Порог'] = f"{threshold:.0%}"

        if similarity >= threshold:
            if similarity >= 0.5:
                self.update_template(username, input_features, learning_rate=0.1)
            return True, f"Успех! Схожесть: {similarity:.1%}", debug_info
        else:
            return False, f"Не совпадает. Схожесть: {similarity:.1%}", debug_info

    def has_profile(self, username):
        return username in self.profiles and self.profiles[username].get('template') is not None

    def delete_profile(self, username):
        if username in self.profiles:
            del self.profiles[username]
            self.save_profiles()
            return True
        return False

    def get_profile_stats(self, username):
        if username not in self.profiles or not self.profiles[username].get('template'):
            return None
        template = self.profiles[username]['template']
        return {
            'mean_flight': template.get('mean_flight', 0),
            'std_flight': template.get('std_flight', 0),
            'mean_dwell': template.get('mean_dwell', 0),
            'std_dwell': template.get('std_dwell', 0),
            'num_samples': template.get('num_samples', 0),
            'num_key_pairs': len(template.get('key_pairs', {})),
            'language': 'EN'
        }
class User:
    def __init__(self, name, password, is_blocked=False, limitation=False,
                 min_length=0, require_digits=False, require_letters=False,
                 require_lowercase=False, require_specials=False, use_biometry=False):
        self.Name = name
        self.Password = password
        self.IsBlocked = is_blocked
        self.Limitation = limitation
        self.MinLength = min_length
        self.RequireDigits = require_digits
        self.RequireLetters = require_letters
        self.RequireLowercase = require_lowercase
        self.RequireSpecials = require_specials
        self.UseBiometry = use_biometry

    def check_password(self, password):
        return self.Password == self.hash_password(password)

    def set_password(self, password):
        self.Password = self.hash_password(password)

    def hash_password(self, password):
        return hashlib.sha256(password.encode()).hexdigest()

    def to_dict(self):
        return {
            'Name': self.Name,
            'Password': self.Password,
            'IsBlocked': self.IsBlocked,
            'Limitation': self.Limitation,
            'MinLength': self.MinLength,
            'RequireDigits': self.RequireDigits,
            'RequireLetters': self.RequireLetters,
            'RequireLowercase': self.RequireLowercase,
            'RequireSpecials': self.RequireSpecials,
            'UseBiometry': self.UseBiometry
        }

    @staticmethod
    def from_dict(data):
        return User(
            data['Name'],
            data['Password'],
            data.get('IsBlocked', False),
            data.get('Limitation', False),
            data.get('MinLength', 0),
            data.get('RequireDigits', False),
            data.get('RequireLetters', False),
            data.get('RequireLowercase', False),
            data.get('RequireSpecials', False),
            data.get('UseBiometry', False)
        )

class FileHelper:
    FILE_PATH = "users.json"

    @staticmethod
    def LoadUsers():
        users = []
        if not os.path.exists(FileHelper.FILE_PATH):
            admin = User("ADMIN", "", False, False)
            admin.set_password("ghbdtn")
            users.append(admin)
            FileHelper.SaveUsers(users)
            return users
        try:
            with open(FileHelper.FILE_PATH, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for user_data in data:
                    users.append(User.from_dict(user_data))
        except Exception as ex:
            print(f"Ошибка загрузки: {ex}")
        return users

    @staticmethod
    def SaveUsers(users):
        try:
            data = [user.to_dict() for user in users]
            with open(FileHelper.FILE_PATH, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as ex:
            print(f"Ошибка сохранения: {ex}")
class BiometryEnrollmentWindow(tk.Toplevel):
    def __init__(self, parent, user, keystroke_auth, on_complete):
        super().__init__(parent)
        self.parent = parent
        self.user = user
        self.keystroke_auth = keystroke_auth
        self.on_complete = on_complete
        self.samples_collected = 0
        self.samples_needed = 8

        self.title(f"Регистрация почерка - {user.Name}")
        self.geometry("550x550")
        self.resizable(False, False)
        self.center_window()

        tk.Label(self, text="РЕГИСТРАЦИЯ КЛАВИАТУРНОГО ПОЧЕРКА", font=("Arial", 14, "bold"), fg="darkblue").pack(
            pady=10)
        tk.Label(self, text=f"Пользователь: {user.Name}", font=("Arial", 12)).pack()

        info_frame = tk.LabelFrame(self, text="Информация", fg="blue")
        info_frame.pack(fill=tk.X, padx=10, pady=10)
        tk.Label(info_frame, text=f"Введите пароль {self.samples_needed} раз.\nПечатайте естественно.",
                 justify=tk.LEFT, fg="gray").pack(padx=10, pady=10)

        self.progress_label = tk.Label(self, text=f"Попытка 1 из {self.samples_needed}", font=("Arial", 10, "bold"),
                                       fg="green")
        self.progress_label.pack(pady=5)
        self.progress_bar = ttk.Progressbar(self, length=350, mode='determinate')
        self.progress_bar.pack(pady=5)
        self.progress_bar['maximum'] = self.samples_needed

        tk.Label(self, text="Введите пароль:", font=("Arial", 11)).pack(pady=10)
        vcmd = (self.register(self.validate_english), '%P')
        self.txt_password = tk.Entry(self, show="*", width=30, font=("Arial", 12), validate='key', validatecommand=vcmd)
        self.txt_password.pack(pady=5)

        self.show_var = tk.BooleanVar()
        tk.Checkbutton(self, text="Показать пароль",
                       command=lambda: self.txt_password.config(show="" if self.show_var.get() else "*"),
                       variable=self.show_var).pack()

        btn_frame = tk.Frame(self)
        btn_frame.pack(pady=20)
        tk.Button(btn_frame, text="ЗАПИСАТЬ ПОЧЕРК", command=self.record_sample, bg="green", fg="white", width=20,
                  height=2).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="ПРОПУСТИТЬ", command=self.skip_enrollment, bg="orange", fg="white", width=15,
                  height=2).pack(side=tk.LEFT, padx=5)

        self.status_text = scrolledtext.ScrolledText(self, wrap=tk.WORD, height=10, font=("Courier", 9))
        self.status_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.status_text.insert(tk.END, "Введите пароль и нажмите 'ЗАПИСАТЬ ПОЧЕРК'\n")

        self.txt_password.bind('<KeyPress>', self.on_key_press)
        self.txt_password.bind('<KeyRelease>', self.on_key_release)
        self.txt_password.bind('<Return>', lambda e: self.record_sample())
        self.keystroke_auth.start_recording()

    def validate_english(self, text):
        allowed = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*()_+-=[]{}|;:,.<>/?`~')
        return all(c in allowed for c in text)

    def center_window(self):
        self.update_idletasks()
        x = self.winfo_screenwidth() // 2 - 275
        y = self.winfo_screenheight() // 2 - 275
        self.geometry(f"+{x}+{y}")

    def on_key_press(self, event):
        if event.char and event.char.isascii():
            self.keystroke_auth.record_key_press(event.char)

    def on_key_release(self, event):
        if event.char and event.char.isascii():
            self.keystroke_auth.record_key_release(event.char)

    def record_sample(self):
        password = self.txt_password.get()
        if not password:
            messagebox.showwarning("Ошибка", "Введите пароль!")
            return
        if not self.user.check_password(password):
            messagebox.showwarning("Ошибка", "Неверный пароль!")
            self.txt_password.delete(0, tk.END)
            self.keystroke_auth.start_recording()
            return

        keystrokes = self.keystroke_auth.stop_recording()
        if len(keystrokes) < len(password):
            messagebox.showwarning("Ошибка", "Не удалось записать почерк. Попробуйте еще раз.")
            self.txt_password.delete(0, tk.END)
            self.keystroke_auth.start_recording()
            return

        if self.samples_collected == 0:
            self.keystroke_auth.enroll_user(self.user.Name, self.user.Password, self.samples_needed)

        self.keystroke_auth.add_sample(self.user.Name, keystrokes, password)
        self.samples_collected += 1

        timestamp = datetime.now().strftime("%H:%M:%S")
        self.status_text.insert(tk.END, f"[{timestamp}] Образец {self.samples_collected} сохранен\n")
        self.status_text.see(tk.END)
        self.progress_bar['value'] = self.samples_collected

        if self.samples_collected >= self.samples_needed:
            self.status_text.insert(tk.END, "\n" + "=" * 50 + "\nРЕГИСТРАЦИЯ ЗАВЕРШЕНА!\n")
            self.status_text.see(tk.END)
            self.user.UseBiometry = True
            FileHelper.SaveUsers(self.parent.users)
            messagebox.showinfo("Успех", "Клавиатурный почерк успешно зарегистрирован!")
            self.on_complete(True)
            self.destroy()
        else:
            self.progress_label.config(text=f"Попытка {self.samples_collected + 1} из {self.samples_needed}")
            self.txt_password.delete(0, tk.END)
            self.keystroke_auth.start_recording()
            messagebox.showinfo("Информация",
                                f"Образец {self.samples_collected} сохранен.\nОсталось {self.samples_needed - self.samples_collected} попыток.")

    def skip_enrollment(self):
        if messagebox.askyesno("Подтверждение", "Пропустить регистрацию?"):
            self.user.UseBiometry = False
            FileHelper.SaveUsers(self.parent.users)
            self.on_complete(False)
            self.destroy()
class ChangePasswordWindow(tk.Toplevel):
    def __init__(self, parent, user_list, current_user, keystroke_auth):
        super().__init__(parent)
        self.users = user_list
        self.current_user = current_user
        self.keystroke_auth = keystroke_auth
        self.parent_window = parent

        self.title("Смена пароля")
        self.geometry("400x300")
        self.resizable(False, False)
        self.center_window()

        tk.Label(self, text="Старый пароль:").grid(row=0, column=0, padx=10, pady=10, sticky=tk.W)
        self.txt_old = tk.Entry(self, show="*", width=20)
        self.txt_old.grid(row=0, column=1, padx=10, pady=10)

        tk.Label(self, text="Новый пароль:").grid(row=1, column=0, padx=10, pady=10, sticky=tk.W)
        self.txt_new = tk.Entry(self, show="*", width=20)
        self.txt_new.grid(row=1, column=1, padx=10, pady=10)

        tk.Label(self, text="Подтверждение:").grid(row=2, column=0, padx=10, pady=10, sticky=tk.W)
        self.txt_confirm = tk.Entry(self, show="*", width=20)
        self.txt_confirm.grid(row=2, column=1, padx=10, pady=10)

        self.biometry_var = tk.BooleanVar(value=self.current_user.UseBiometry)
        tk.Checkbutton(self, text="Использовать клавиатурный почерк", variable=self.biometry_var).grid(row=3, column=0,
                                                                                                       columnspan=2,
                                                                                                       pady=10)

        btn_frame = tk.Frame(self)
        btn_frame.grid(row=4, column=0, columnspan=2, pady=10)
        tk.Button(btn_frame, text="Сохранить", command=self.save, width=10).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Отмена", command=self.destroy, width=10).pack(side=tk.LEFT, padx=5)

    def center_window(self):
        self.update_idletasks()
        x = self.master.winfo_x() + (self.master.winfo_width() // 2) - 200
        y = self.master.winfo_y() + (self.master.winfo_height() // 2) - 150
        self.geometry(f"+{x}+{y}")

    def save(self):
        old = self.txt_old.get()
        new = self.txt_new.get()
        confirm = self.txt_confirm.get()

        if not self.current_user.check_password(old):
            messagebox.showwarning("Ошибка", "Неверный старый пароль!")
            return
        if new != confirm:
            messagebox.showwarning("Ошибка", "Новые пароли не совпадают!")
            return
        if len(new) < 4:
            messagebox.showwarning("Ошибка", "Пароль должен содержать минимум 4 символа!")
            return

        self.current_user.set_password(new)
        self.current_user.UseBiometry = self.biometry_var.get()
        FileHelper.SaveUsers(self.users)

        if self.biometry_var.get() and not self.keystroke_auth.has_profile(self.current_user.Name):
            messagebox.showinfo("Информация", "Сейчас будет запущена регистрация вашего почерка.")
            self.destroy()

            def on_complete(success):
                if success:
                    messagebox.showinfo("Успех", "Клавиатурный почерк зарегистрирован!")
                else:
                    self.current_user.UseBiometry = False
                    FileHelper.SaveUsers(self.users)

            BiometryEnrollmentWindow(self.parent_window, self.current_user, self.keystroke_auth, on_complete)
        else:
            messagebox.showinfo("Успех", "Пароль успешно изменен!")
            self.destroy()
class TestBiometryWindow(tk.Toplevel):
    def __init__(self, parent, user, keystroke_auth):
        super().__init__(parent)
        self.parent = parent
        self.user = user
        self.keystroke_auth = keystroke_auth
        self.recording = False

        self.title(f"Тестирование почерка - {user.Name}")
        self.geometry("750x650")
        self.center_window()

        tk.Label(self, text="ТЕСТИРОВАНИЕ КЛАВИАТУРНОГО ПОЧЕРКА", font=("Arial", 14, "bold"), fg="darkblue").pack(
            pady=10)
        tk.Label(self, text=f"Пользователь: {user.Name}", font=("Arial", 12)).pack()

        stats = self.keystroke_auth.get_profile_stats(user.Name)
        if stats:
            info_frame = tk.LabelFrame(self, text="Профиль", fg="green")
            info_frame.pack(fill=tk.X, padx=10, pady=5)
            info_text = f"Скорость печати: {stats['mean_flight']:.0f} мс\nУдержание клавиш: {stats['mean_dwell']:.0f} мс"
            tk.Label(info_frame, text=info_text, justify=tk.LEFT).pack(padx=10, pady=5)

        tk.Label(self, text="Введите пароль:", font=("Arial", 11)).pack(pady=10)
        self.txt_test = tk.Entry(self, show="*", width=30, font=("Arial", 12))
        self.txt_test.pack(pady=5)

        self.show_var = tk.BooleanVar()
        tk.Checkbutton(self, text="Показать пароль",
                       command=lambda: self.txt_test.config(show="" if self.show_var.get() else "*"),
                       variable=self.show_var).pack()

        btn_frame = tk.Frame(self)
        btn_frame.pack(pady=20)
        tk.Button(btn_frame, text="ПРОВЕРИТЬ", command=self.test_keystroke, bg="blue", fg="white", width=15,
                  height=2).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="ПЕРЕРЕГИСТРИРОВАТЬ", command=self.renew_biometry, bg="orange", fg="white", width=20,
                  height=2).pack(side=tk.LEFT, padx=5)

        result_frame = tk.LabelFrame(self, text="Результат")
        result_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.txt_result = scrolledtext.ScrolledText(result_frame, wrap=tk.WORD, font=("Courier", 10))
        self.txt_result.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.txt_result.insert(tk.END, "Инструкция:\n" + "=" * 50 + "\n1. Введите пароль\n2. Нажмите 'ПРОВЕРИТЬ'\n\n")

        self.txt_test.bind('<KeyPress>', self.on_key_press)
        self.txt_test.bind('<KeyRelease>', self.on_key_release)

    def center_window(self):
        self.update_idletasks()
        x = self.master.winfo_x() + (self.master.winfo_width() // 2) - 375
        y = self.master.winfo_y() + (self.master.winfo_height() // 2) - 325
        self.geometry(f"+{x}+{y}")

    def on_key_press(self, event):
        if event.char and event.char.isascii():
            if not self.recording:
                self.keystroke_auth.start_recording()
                self.recording = True
            self.keystroke_auth.record_key_press(event.char)

    def on_key_release(self, event):
        if event.char and event.char.isascii() and self.recording:
            self.keystroke_auth.record_key_release(event.char)

    def test_keystroke(self):
        password = self.txt_test.get()
        if not password:
            messagebox.showwarning("Ошибка", "Введите пароль!")
            return
        if not self.user.check_password(password):
            messagebox.showwarning("Ошибка", "Неверный пароль!")
            self.txt_test.delete(0, tk.END)
            self.recording = False
            return

        if self.recording:
            keystrokes = self.keystroke_auth.stop_recording()
            self.recording = False
        else:
            messagebox.showwarning("Ошибка", "Не удалось записать почерк!")
            self.txt_test.delete(0, tk.END)
            return

        success, message, debug = self.keystroke_auth.authenticate(self.user.Name, keystrokes, password)

        self.txt_result.insert(tk.END, "\n" + "=" * 50 + f"\nВремя: {datetime.now().strftime('%H:%M:%S')}\n")
        self.txt_result.insert(tk.END,
                               f"Результат: {'УСПЕШНО' if success else 'НЕ УСПЕШНО'}\n{message}\n\nДетали:\n" + "-" * 40 + "\n")
        for key, value in debug.items():
            self.txt_result.insert(tk.END, f"{key}: {value}\n")
        self.txt_result.see(tk.END)
        self.txt_test.delete(0, tk.END)

    def renew_biometry(self):
        if messagebox.askyesno("Подтверждение", "Перерегистрировать клавиатурный почерк?"):
            self.keystroke_auth.delete_profile(self.user.Name)

            def on_complete(success):
                if success:
                    self.user.UseBiometry = True
                    FileHelper.SaveUsers(self.parent.users)
                    messagebox.showinfo("Успех", "Почерк перерегистрирован!")
                    self.destroy()
                else:
                    self.user.UseBiometry = False

            BiometryEnrollmentWindow(self, self.user, self.keystroke_auth, on_complete)
class UserWindow(tk.Toplevel):
    def __init__(self, parent, user_list, current_user, keystroke_auth):
        super().__init__(parent)
        self.users = user_list
        self.current_user = current_user
        self.login_window = parent
        self.keystroke_auth = keystroke_auth

        self.title(f"Пользователь: {current_user.Name}")
        self.geometry("400x350")
        self.resizable(False, False)
        self.center_window()

        tk.Label(self, text=f"Добро пожаловать, {current_user.Name}!", font=("Arial", 14, "bold")).pack(pady=20)

        status = "Активна" if current_user.UseBiometry else "Не используется"
        if current_user.UseBiometry and self.keystroke_auth.has_profile(current_user.Name):
            status += " ✓ "

        tk.Label(self, text=f"Биометрия: {status}", font=("Arial", 10),
                 fg="blue" if current_user.UseBiometry else "gray").pack()

        tk.Button(self, text="Сменить пароль", command=self.change_password, width=25, height=2).pack(pady=8)
        tk.Button(self, text="Клавиатурный почерк", command=self.manage_biometry, width=25, height=2).pack(pady=8)
        if self.keystroke_auth.has_profile(current_user.Name):
            tk.Button(self, text="Тестирование почерка", command=self.test_biometry, width=25, height=2, bg="orange",
                      fg="white").pack(pady=8)
        tk.Button(self, text="Выход", command=self.exit_app, width=25, height=2).pack(pady=8)

        self.protocol("WM_DELETE_WINDOW", self.exit_app)

    def center_window(self):
        self.update_idletasks()
        x = self.master.winfo_x() + (self.master.winfo_width() // 2) - 200
        y = self.master.winfo_y() + (self.master.winfo_height() // 2) - 175
        self.geometry(f"+{x}+{y}")

    def test_biometry(self):
        TestBiometryWindow(self, self.current_user, self.keystroke_auth)

    def change_password(self):
        ChangePasswordWindow(self, self.users, self.current_user, self.keystroke_auth)

    def manage_biometry(self):
        if self.keystroke_auth.has_profile(self.current_user.Name):
            if messagebox.askyesno("Клавиатурный почерк", "Перерегистрировать клавиатурный почерк?"):
                self.keystroke_auth.delete_profile(self.current_user.Name)

                def on_complete(success):
                    if success:
                        self.current_user.UseBiometry = True
                        FileHelper.SaveUsers(self.users)
                        messagebox.showinfo("Успех", "Почерк перерегистрирован!")
                    self.destroy()

                BiometryEnrollmentWindow(self, self.current_user, self.keystroke_auth, on_complete)
        else:
            def on_complete(success):
                if success:
                    self.current_user.UseBiometry = True
                    FileHelper.SaveUsers(self.users)
                    messagebox.showinfo("Успех", "Клавиатурный почерк зарегистрирован!")

            BiometryEnrollmentWindow(self, self.current_user, self.keystroke_auth, on_complete)

    def exit_app(self):
        self.login_window.deiconify()
        self.destroy()
class AdminWindow(tk.Toplevel):
    def __init__(self, parent, user_list, admin, keystroke_auth):
        super().__init__(parent)
        self.users = user_list
        self.current_admin = admin
        self.login_window = parent
        self.keystroke_auth = keystroke_auth

        self.title(f"Администратор: {admin.Name}")
        self.geometry("450x600")
        self.resizable(False, False)
        self.center_window()

        tk.Label(self, text="ПАНЕЛЬ АДМИНИСТРАТОРА", font=("Arial", 16, "bold"), fg="darkblue").pack(pady=15)

        frame = tk.Frame(self)
        frame.pack(pady=20)

        buttons = [
            ("Список пользователей", self.view_users),
            ("Добавить пользователя", self.add_user),
            ("Удалить пользователя", self.delete_user),
            ("Блокировка пользователя", self.block_user),
            ("Управление биометрией", self.manage_biometry),
            ("Сменить пароль", self.change_password),
            ("Выход", self.exit_app)
        ]

        for text, cmd in buttons:
            tk.Button(frame, text=text, command=cmd, width=30, height=2).pack(pady=5)

        self.protocol("WM_DELETE_WINDOW", self.exit_app)

    def center_window(self):
        self.update_idletasks()
        x = self.master.winfo_x() + (self.master.winfo_width() // 2) - 225
        y = self.master.winfo_y() + (self.master.winfo_height() // 2) - 300
        self.geometry(f"+{x}+{y}")

    def view_users(self):
        window = tk.Toplevel(self)
        window.title("Список пользователей")
        window.geometry("850x400")
        self.center_child(window)

        tree = ttk.Treeview(window, columns=("Имя", "Заблокирован", "Биометрия", "Язык"), show="headings")
        tree.heading("Имя", text="Имя")
        tree.heading("Заблокирован", text="Заблокирован")
        tree.heading("Биометрия", text="Клавиатурный почерк")
        tree.heading("Язык", text="Язык профиля")
        tree.column("Имя", width=150)
        tree.column("Заблокирован", width=100)
        tree.column("Биометрия", width=180)
        tree.column("Язык", width=100)

        for user in self.users:
            bio_status = "Активна" if user.UseBiometry and self.keystroke_auth.has_profile(
                user.Name) else "Не используется"
            if user.UseBiometry and not self.keystroke_auth.has_profile(user.Name):
                bio_status = "Требуется регистрация"
            tree.insert("", "end", values=(user.Name, "Да" if user.IsBlocked else "Нет", bio_status, "EN"))

        tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        tk.Button(window, text="Закрыть", command=window.destroy).pack(pady=10)

    def center_child(self, window):
        window.update_idletasks()
        x = self.winfo_x() + (self.winfo_width() // 2) - (window.winfo_width() // 2)
        y = self.winfo_y() + (self.winfo_height() // 2) - (window.winfo_height() // 2)
        window.geometry(f"+{x}+{y}")

    def add_user(self):
        name = simpledialog.askstring("Добавление", "Введите имя:", parent=self)
        if not name or name.strip() == "":
            return
        for user in self.users:
            if user.Name == name:
                messagebox.showwarning("Ошибка", "Пользователь уже существует!")
                return
        password = simpledialog.askstring("Пароль", "Введите пароль:", parent=self, show="*")
        if not password:
            return
        confirm = simpledialog.askstring("Подтверждение", "Подтвердите пароль:", parent=self, show="*")
        if password != confirm:
            messagebox.showwarning("Ошибка", "Пароли не совпадают!")
            return

        new_user = User(name, "", False, False)
        new_user.set_password(password)
        self.users.append(new_user)
        FileHelper.SaveUsers(self.users)

        if messagebox.askyesno("Биометрия", f"Пользователь {name} добавлен!\n\nНастроить клавиатурный почерк?"):
            def on_complete(success):
                if success:
                    new_user.UseBiometry = True
                    FileHelper.SaveUsers(self.users)
                messagebox.showinfo("Успех", f"Пользователь {name} успешно добавлен!")

            BiometryEnrollmentWindow(self, new_user, self.keystroke_auth, on_complete)
        else:
            messagebox.showinfo("Успех", f"Пользователь {name} успешно добавлен!")

    def delete_user(self):
        name = simpledialog.askstring("Удаление", "Введите имя пользователя для удаления:", parent=self)
        if not name or name == "ADMIN":
            messagebox.showwarning("Ошибка", "Нельзя удалить администратора!")
            return
        for i, user in enumerate(self.users):
            if user.Name == name:
                if messagebox.askyesno("Подтверждение", f"Удалить пользователя {name}?"):
                    if self.keystroke_auth.has_profile(name):
                        self.keystroke_auth.delete_profile(name)
                    del self.users[i]
                    FileHelper.SaveUsers(self.users)
                    messagebox.showinfo("Успех", f"Пользователь {name} удален!")
                return
        messagebox.showwarning("Ошибка", "Пользователь не найден!")

    def block_user(self):
        name = simpledialog.askstring("Блокировка", "Введите имя:", parent=self)
        if not name:
            return
        for user in self.users:
            if user.Name == name:
                user.IsBlocked = not user.IsBlocked
                FileHelper.SaveUsers(self.users)
                status = "заблокирован" if user.IsBlocked else "разблокирован"
                messagebox.showinfo("Успех", f"Пользователь {name} {status}")
                return
        messagebox.showwarning("Ошибка", "Пользователь не найден!")

    def manage_biometry(self):
        name = simpledialog.askstring("Биометрия", "Введите имя пользователя:", parent=self)
        if not name:
            return
        user = next((u for u in self.users if u.Name == name), None)
        if not user:
            messagebox.showwarning("Ошибка", "Пользователь не найден!")
            return
        if self.keystroke_auth.has_profile(name):
            if messagebox.askyesno("Биометрия", f"Удалить биометрический профиль пользователя {name}?"):
                self.keystroke_auth.delete_profile(name)
                user.UseBiometry = False
                FileHelper.SaveUsers(self.users)
                messagebox.showinfo("Успех", "Профиль удален!")
        else:
            if messagebox.askyesno("Биометрия", f"Зарегистрировать клавиатурный почерк для {name}?"):
                def on_complete(success):
                    if success:
                        user.UseBiometry = True
                        FileHelper.SaveUsers(self.users)

                BiometryEnrollmentWindow(self, user, self.keystroke_auth, on_complete)

    def change_password(self):
        old = simpledialog.askstring("Смена пароля", "Старый пароль:", parent=self, show="*")
        if not old or not self.current_admin.check_password(old):
            messagebox.showwarning("Ошибка", "Неверный пароль!")
            return
        new = simpledialog.askstring("Смена пароля", "Новый пароль:", parent=self, show="*")
        confirm = simpledialog.askstring("Смена пароля", "Подтвердите:", parent=self, show="*")
        if new != confirm:
            messagebox.showwarning("Ошибка", "Пароли не совпадают!")
            return
        if len(new) < 4:
            messagebox.showwarning("Ошибка", "Пароль должен содержать минимум 4 символа!")
            return
        self.current_admin.set_password(new)
        FileHelper.SaveUsers(self.users)
        messagebox.showinfo("Успех", "Пароль изменен!")

    def exit_app(self):
        self.login_window.deiconify()
        self.destroy()
class LoginWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.users = FileHelper.LoadUsers()
        self.keystroke_auth = KeystrokeAuthenticator()
        self.attempts = 0
        self.recording_active = False

        self.title("Система контроля доступа")
        self.geometry("450x400")
        self.resizable(False, False)
        self.center_window()

        tk.Label(self, text="ВХОД В СИСТЕМУ", font=("Arial", 16, "bold"), fg="darkblue").pack(pady=20)

        frame = tk.Frame(self)
        frame.pack(pady=20)

        tk.Label(frame, text="Логин:", font=("Arial", 11)).grid(row=0, column=0, pady=10, sticky=tk.W)
        self.txt_login = tk.Entry(frame, width=25, font=("Arial", 11))
        self.txt_login.grid(row=0, column=1, pady=10)
        self.txt_login.bind('<KeyRelease>', self.on_login_change)

        tk.Label(frame, text="Пароль:", font=("Arial", 11)).grid(row=1, column=0, pady=10, sticky=tk.W)
        self.txt_password = tk.Entry(frame, show="*", width=25, font=("Arial", 11))
        self.txt_password.grid(row=1, column=1, pady=10)

        self.biometry_info = tk.Label(self, text="", font=("Arial", 9), fg="gray")
        self.biometry_info.pack()

        tk.Button(self, text="ВОЙТИ", command=self.login, bg="green", fg="white", width=20, height=2,
                  font=("Arial", 10, "bold")).pack(pady=10)

        self.txt_password.bind('<KeyPress>', self.on_key_press)
        self.txt_password.bind('<KeyRelease>', self.on_key_release)
        self.txt_password.bind('<Return>', lambda e: self.login())

    def center_window(self):
        self.update_idletasks()
        x = (self.winfo_screenwidth() // 2) - 225
        y = (self.winfo_screenheight() // 2) - 200
        self.geometry(f"+{x}+{y}")

    def on_login_change(self, event):
        login = self.txt_login.get()
        user = self._find_user(login)
        if user and user.UseBiometry and self.keystroke_auth.has_profile(user.Name):
            self.biometry_info.config(text="Будет проверен клавиатурный почерк", fg="green")
        elif user and user.UseBiometry:
            self.biometry_info.config(text="Требуется регистрация почерка", fg="orange")
        else:
            self.biometry_info.config(text="")

    def on_key_press(self, event):
        login = self.txt_login.get()
        user = self._find_user(login)
        if user and user.UseBiometry and event.char and event.char.isascii():
            if not self.recording_active:
                self.keystroke_auth.start_recording()
                self.recording_active = True
            self.keystroke_auth.record_key_press(event.char)

    def on_key_release(self, event):
        login = self.txt_login.get()
        user = self._find_user(login)
        if user and user.UseBiometry and self.recording_active and event.char and event.char.isascii():
            self.keystroke_auth.record_key_release(event.char)

    def _find_user(self, login):
        for u in self.users:
            if u.Name == login:
                return u
        return None

    def login(self):
        login = self.txt_login.get()
        password = self.txt_password.get()

        if self.recording_active:
            keystrokes = self.keystroke_auth.stop_recording()
            self.recording_active = False
        else:
            keystrokes = []

        user = self._find_user(login)

        if not user:
            messagebox.showwarning("Ошибка", "Пользователь не найден!")
            self.txt_password.delete(0, tk.END)
            return
        if user.IsBlocked:
            messagebox.showwarning("Ошибка", "Пользователь заблокирован!")
            self.txt_password.delete(0, tk.END)
            return
        if not user.check_password(password):
            self.attempts += 1
            messagebox.showwarning("Ошибка", "Неверный пароль!")
            self.txt_password.delete(0, tk.END)
            if self.attempts >= 3:
                messagebox.showerror("Ошибка", "Превышено количество попыток!")
                self.destroy()
            return

        self.attempts = 0

        if user.UseBiometry:
            if not self.keystroke_auth.has_profile(user.Name):
                if messagebox.askyesno("Биометрия", "Зарегистрировать клавиатурный почерк?"):
                    self.withdraw()

                    def on_complete(success):
                        if success:
                            user.UseBiometry = True
                            FileHelper.SaveUsers(self.users)
                            self._authorize_user(user)
                        else:
                            self.deiconify()
                            self.txt_password.delete(0, tk.END)

                    BiometryEnrollmentWindow(self, user, self.keystroke_auth, on_complete)
                    return
                else:
                    user.UseBiometry = False
                    FileHelper.SaveUsers(self.users)
                    self._authorize_user(user)
            else:
                if len(keystrokes) < len(password):
                    messagebox.showwarning("Ошибка", "Не удалось записать почерк.\nПечатайте пароль без пауз.")
                    self.txt_password.delete(0, tk.END)
                    return

                success, message, debug = self.keystroke_auth.authenticate(user.Name, keystrokes, password)

                if not success:
                    msg = f"{message}\n\n"
                    for key, value in debug.items():
                        if key not in ['Итоговая схожесть', 'Порог']:
                            msg += f"{key}: {value}\n"
                    msg += f"\n{debug.get('Итоговая схожесть', '')}"
                    messagebox.showwarning("Ошибка", msg)
                    self.txt_password.delete(0, tk.END)
                    return

                messagebox.showinfo("Успех", message)
                self.txt_password.delete(0, tk.END)
                self._authorize_user(user)
        else:
            self.txt_password.delete(0, tk.END)
            self._authorize_user(user)

    def _authorize_user(self, user):
        self.withdraw()
        if user.Name == "ADMIN":
            AdminWindow(self, self.users, user, self.keystroke_auth)
        else:
            UserWindow(self, self.users, user, self.keystroke_auth)
if __name__ == "__main__":
    app = LoginWindow()
    app.mainloop()
