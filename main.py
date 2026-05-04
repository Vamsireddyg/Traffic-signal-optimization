import cv2
from ultralytics import YOLO
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

class SmartTrafficApp:
    def __init__(self, root):
        self.root = root
        self.root.title("{Real-Time AI-Driven Traffic Signal Optimization for Multi-Directional Flow}")
        self.root.geometry("1600x900") 
        
        # Color Palette (Dark Mode)
        self.bg_color = "#0B0E14"       
        self.card_color = "#151923"     
        self.text_color = "#E2E8F0"     
        self.accent_green = "#22C55E"
        self.accent_purple = "#8B5CF6"
        
        # Traffic Light Colors 
        self.colors = {
            "red_on": "#FF3B30", "red_off": "#4A1010",
            "orange_on": "#FF9500", "orange_off": "#4A3000",
            "green_on": "#34C759", "green_off": "#0A3A15"
        }
        
        self.root.configure(bg=self.bg_color)

        # Model & State
        self.model = YOLO("yolov8n.pt")
        self.vehicle_classes = [2, 3, 5, 7] # Cars, motorcycles, buses, trucks
        self.caps = {"N": None, "S": None, "E": None, "W": None}
        self.counts = {"N": 0, "S": 0, "E": 0, "W": 0}
        self.frames_processed = {"N": 0, "S": 0, "E": 0, "W": 0}
        
        # Buffer to keep the video smooth
        self.last_clean_frames = {"N": None, "S": None, "E": None, "W": None}
        
        self.current_phase = "NS" 
        self.timer = 60
        self.transitioning = False 
        self.orange_timer = 0
        
        self.frame_skip = 3 
        self.cycle_count = 0

        self.setup_ui()
        self.update_loop()

    def setup_ui(self):
        self.main_container = tk.Frame(self.root, bg=self.bg_color)
        self.main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        # Left Side (Video & Signals Grid)
        self.left_frame = tk.Frame(self.main_container, bg=self.bg_color)
        self.left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Right Side (Stats Panel)
        self.right_frame = tk.Frame(self.main_container, bg=self.bg_color, width=300)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(20, 0))

        # --- Build Video & Signal Grid ---
        self.video_canvases = {}
        self.video_images = {} 

        # Row 0: North -> NS Signal -> South
        self.create_video_card(self.left_frame, "↓ NORTH", "N", 0, 0)
        self.ns_canvas, self.ns_lights, self.ns_timer_label = self.create_signal_widget(self.left_frame, "N-S SIGNAL", 0, 1)
        self.create_video_card(self.left_frame, "↑ SOUTH", "S", 0, 2)

        # Row 1: East -> EW Signal -> West
        self.create_video_card(self.left_frame, "← EAST", "E", 1, 0)
        self.ew_canvas, self.ew_lights, self.ew_timer_label = self.create_signal_widget(self.left_frame, "E-W SIGNAL", 1, 1)
        self.create_video_card(self.left_frame, "→ WEST", "W", 1, 2)

        # --- Build Right Panel (AI Logs & Stats) ---
        decision_frame = tk.Frame(self.right_frame, bg=self.card_color, padx=15, pady=15)
        decision_frame.pack(fill=tk.X, pady=10)
        tk.Label(decision_frame, text="🧠 AI Routing Engine", fg=self.accent_purple, bg=self.card_color, font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.decision_label = tk.Label(decision_frame, text="System Normal. Maintaining.", fg=self.text_color, bg=self.card_color, font=("Segoe UI", 11), wraplength=250, justify="left")
        self.decision_label.pack(anchor="w", pady=(10, 0))

        stats_frame = tk.Frame(self.right_frame, bg=self.card_color, padx=15, pady=15)
        stats_frame.pack(fill=tk.X, pady=10)
        tk.Label(stats_frame, text="LIVE TRAFFIC COUNTS", fg="#64748B", bg=self.card_color, font=("Segoe UI", 10, "bold")).pack(pady=(0, 10))
        
        self.stat_labels = {}
        grid_f = tk.Frame(stats_frame, bg=self.card_color)
        grid_f.pack()
        for i, d in enumerate(["N", "S", "E", "W"]):
            tk.Label(grid_f, text=d, fg="#64748B", bg=self.card_color, font=("Segoe UI", 12)).grid(row=0, column=i, padx=15)
            lbl = tk.Label(grid_f, text="0", fg=self.text_color, bg=self.card_color, font=("Segoe UI", 16, "bold"))
            lbl.grid(row=1, column=i, padx=15)
            self.stat_labels[d] = lbl

        self.totals_label = tk.Label(stats_frame, text="N-S Total: 0   |   E-W Total: 0", fg=self.accent_green, bg=self.card_color, font=("Segoe UI", 12, "bold"))
        self.totals_label.pack(pady=(20, 0))


    def create_video_card(self, parent, title, key, row, col):
        card = tk.Frame(parent, bg=self.card_color, bd=0, padx=10, pady=10)
        card.grid(row=row, column=col, padx=10, pady=10)
        tk.Label(card, text=title, fg=self.text_color, bg=self.card_color, font=("Segoe UI", 12, "bold")).pack(pady=(0, 10))

        canvas = tk.Canvas(card, width=440, height=280, bg="#000000", highlightthickness=0)
        canvas.pack()
        canvas.create_text(220, 140, text="Click to Upload Video", fill="#64748B", font=("Segoe UI", 12))
        canvas.bind("<Button-1>", lambda e, d=key: self.upload_video(d))
        self.video_canvases[key] = canvas

    def create_signal_widget(self, parent, title, row, col):
        frame = tk.Frame(parent, bg=self.bg_color)
        frame.grid(row=row, column=col, padx=20, pady=10)
        
        tk.Label(frame, text=title, fg="white", bg=self.bg_color, font=("Segoe UI", 10, "bold")).pack(pady=5)
        
        c = tk.Canvas(frame, width=80, height=200, bg=self.bg_color, highlightthickness=0)
        c.pack()
        c.create_rectangle(15, 10, 65, 190, fill="#111111", outline="#333", width=2) 
        
        lights = {
            "red": c.create_oval(20, 20, 60, 60, fill=self.colors["red_off"]),
            "orange": c.create_oval(20, 75, 60, 115, fill=self.colors["orange_off"]),
            "green": c.create_oval(20, 130, 60, 170, fill=self.colors["green_off"])
        }
        
        timer_lbl = tk.Label(frame, text="60s", fg="white", bg=self.bg_color, font=("Segoe UI", 24, "bold"))
        timer_lbl.pack(pady=(10, 0))
        
        return c, lights, timer_lbl

    def upload_video(self, direction):
        path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mov")])
        if path:
            self.caps[direction] = cv2.VideoCapture(path)
            self.frames_processed[direction] = 0

    def initiate_switch(self, reason_text):
        if not self.transitioning:
            self.transitioning = True
            self.orange_timer = 3 
            self.decision_label.config(text=f"{reason_text}\nInitiating safe transition...", fg="#FF3B30")

    def apply_light_colors(self, canvas, light_dict, state):
        canvas.itemconfig(light_dict["red"], fill=self.colors["red_on"] if state == "red" else self.colors["red_off"])
        canvas.itemconfig(light_dict["orange"], fill=self.colors["orange_on"] if state == "orange" else self.colors["orange_off"])
        canvas.itemconfig(light_dict["green"], fill=self.colors["green_on"] if state == "green" else self.colors["green_off"])

    def update_loop(self):
        self.cycle_count += 1
        run_yolo = (self.cycle_count % self.frame_skip == 0)

        for d, cap in self.caps.items():
            if cap:
                ret, frame = cap.read()
                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()

                self.frames_processed[d] += 1
                frame = cv2.resize(frame, (440, 280))

                # --- INVISIBLE AI DETECTION (NO BOXES) ---
                if run_yolo:
                    # Run prediction targeting only vehicles
                    results = self.model.predict(frame, classes=self.vehicle_classes, verbose=False)
                    
                    # Count the vehicles silently in the background
                    self.counts[d] = len(results[0].boxes)
                    
                    # Save the clean frame so it doesn't flicker
                    self.last_clean_frames[d] = frame

                # Display the clean, untouched video frame
                display_frame = self.last_clean_frames[d] if self.last_clean_frames[d] is not None else frame
                # ----------------------------------------------

                img = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(img)
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_images[d] = imgtk 

                c = self.video_canvases[d]
                c.delete("all")
                c.create_image(0, 0, image=imgtk, anchor="nw")
                
                # Small UI overlay for frames and counts
                c.create_rectangle(320, 10, 430, 40, fill="#000000", stipple="gray50", outline="")
                c.create_text(375, 25, text=f"{self.frames_processed[d]} frames", fill="white")
                c.create_rectangle(320, 45, 430, 75, fill=self.accent_green, outline="")
                c.create_text(375, 60, text=f"{self.counts[d]} vehicles", fill="black", font=("Segoe UI", 10, "bold"))

        ns_total = self.counts["N"] + self.counts["S"]
        ew_total = self.counts["E"] + self.counts["W"]

        if self.cycle_count % 30 == 0: 
            if self.transitioning:
                self.orange_timer -= 1
                if self.orange_timer <= 0:
                    self.transitioning = False
                    self.current_phase = "EW" if self.current_phase == "NS" else "NS"
                    self.timer = 60
                    self.decision_label.config(text=f"Phase switched. Standard monitoring active.", fg=self.text_color)
            else:
                self.timer -= 1

        density_threshold = 15 

        if not self.transitioning:
            if self.current_phase == "NS":
                if self.timer <= 0:
                    self.initiate_switch("Standard Timer Cycle Expired.")
                elif ew_total >= ns_total + density_threshold:
                    self.initiate_switch(f"AI Override: Heavy E-W Congestion detected ({ew_total} vs {ns_total}).")
                elif ns_total == 0 and ew_total > 0:
                    self.initiate_switch("AI Override: N-S Lane Empty.")
                    
            elif self.current_phase == "EW":
                if self.timer <= 0:
                    self.initiate_switch("Standard Timer Cycle Expired.")
                elif ns_total >= ew_total + density_threshold:
                    self.initiate_switch(f"AI Override: Heavy N-S Congestion detected ({ns_total} vs {ew_total}).")
                elif ew_total == 0 and ns_total > 0:
                    self.initiate_switch("AI Override: E-W Lane Empty.")

        for d in ["N", "S", "E", "W"]:
            self.stat_labels[d].config(text=str(self.counts[d]))
        self.totals_label.config(text=f"N-S Total: {ns_total}   |   E-W Total: {ew_total}")

        display_time = str(self.orange_timer) + "s" if self.transitioning else str(self.timer) + "s"
        
        self.ns_timer_label.config(text=display_time, fg=self.colors["orange_on"] if self.transitioning else "white")
        self.ew_timer_label.config(text=display_time, fg=self.colors["orange_on"] if self.transitioning else "white")

        if self.transitioning:
            if self.current_phase == "NS":
                self.apply_light_colors(self.ns_canvas, self.ns_lights, "orange")
                self.apply_light_colors(self.ew_canvas, self.ew_lights, "red")
            else:
                self.apply_light_colors(self.ns_canvas, self.ns_lights, "red")
                self.apply_light_colors(self.ew_canvas, self.ew_lights, "orange")
        else:
            if self.current_phase == "NS":
                self.apply_light_colors(self.ns_canvas, self.ns_lights, "green")
                self.apply_light_colors(self.ew_canvas, self.ew_lights, "red")
            else:
                self.apply_light_colors(self.ns_canvas, self.ns_lights, "red")
                self.apply_light_colors(self.ew_canvas, self.ew_lights, "green")

        self.root.after(33, self.update_loop)

if __name__ == "__main__":
    root = tk.Tk()
    app = SmartTrafficApp(root)
    root.mainloop()