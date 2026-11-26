import ctypes
import os
import shutil
import time
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk


class ImagenC(ctypes.Structure):
    _fields_ = [
        ("ancho", ctypes.c_long),
        ("alto", ctypes.c_long),
        ("bpp", ctypes.c_int),
        ("stride", ctypes.c_long),
        ("offset", ctypes.c_long),
        ("header", ctypes.POINTER(ctypes.c_ubyte)),
        ("pix", ctypes.POINTER(ctypes.c_ubyte)),
    ]


class MotorTransformacionesC:
    FUNCIONES = [
        ("inv_hor_color", "Espejo horizontal color"),
        ("inv_hor_bn", "Espejo horizontal gris"),
        ("inv_ver_color", "Inversión vertical color"),
        ("inv_ver_bn", "Inversión vertical gris"),
        ("blur_color", "Desenfoque color"),
        ("blur_bn", "Desenfoque gris"),
        ("borde_dx", "Borde Sobel d/dx"),
        ("borde_dy", "Borde Sobel d/dy"),
    ]

    def __init__(self, ruta_lib):
        if not os.path.exists(ruta_lib):
            raise FileNotFoundError(f"No se encontró la librería: {ruta_lib}")

        self.ruta_lib = ruta_lib
        gcc_path = shutil.which("gcc")
        if gcc_path and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(os.path.dirname(gcc_path))

        self.lib = ctypes.CDLL(ruta_lib)

        self.lib.leer_imagen.argtypes = [ctypes.c_char_p, ctypes.POINTER(ImagenC)]
        self.lib.leer_imagen.restype = ctypes.c_int

        self.lib.guardar_imagen.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ImagenC),
            ctypes.POINTER(ctypes.c_ubyte),
        ]
        self.lib.guardar_imagen.restype = None

        self.lib.liberar_imagen.argtypes = [ctypes.POINTER(ImagenC)]
        self.lib.liberar_imagen.restype = None

        if hasattr(self.lib, "obtener_hilos_configurados"):
            self.lib.obtener_hilos_configurados.argtypes = []
            self.lib.obtener_hilos_configurados.restype = ctypes.c_int
            self.hilos_c = self.lib.obtener_hilos_configurados()
        else:
            self.lib.omp_get_max_threads.argtypes = []
            self.lib.omp_get_max_threads.restype = ctypes.c_int
            self.hilos_c = self.lib.omp_get_max_threads()

        self.funcs = {}
        for clave, _ in self.FUNCIONES:
            fn = getattr(self.lib, clave)
            if clave in ("blur_color", "blur_bn"):
                fn.argtypes = [
                    ctypes.POINTER(ImagenC),
                    ctypes.POINTER(ctypes.c_ubyte),
                    ctypes.POINTER(ctypes.c_ubyte),
                    ctypes.c_int,
                ]
            else:
                fn.argtypes = [
                    ctypes.POINTER(ImagenC),
                    ctypes.POINTER(ctypes.c_ubyte),
                    ctypes.POINTER(ctypes.c_ubyte),
                ]
            fn.restype = None
            self.funcs[clave] = fn

        self.libc = ctypes.CDLL("msvcrt")
        self.libc.free.argtypes = [ctypes.c_void_p]

    def cargar_bmp(self, ruta):
        img = ImagenC()
        ok = self.lib.leer_imagen(ruta.encode("utf-8"), ctypes.byref(img))
        if not ok:
            raise RuntimeError(f"leer_imagen() falló con: {ruta}")
        return img

    def crear_destino(self, img):
        tam = int(img.stride) * int(img.alto)
        buf = (ctypes.c_ubyte * tam)()
        return ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte)), buf

    def transformar(self, clave, img, dst_ptr, kernel=27):
        if clave in ("blur_color", "blur_bn"):
            self.funcs[clave](ctypes.byref(img), img.pix, dst_ptr, int(kernel))
        else:
            self.funcs[clave](ctypes.byref(img), img.pix, dst_ptr)

    def guardar_bmp(self, ruta_salida, img, dst_ptr):
        self.lib.guardar_imagen(ruta_salida.encode("utf-8"), ctypes.byref(img), dst_ptr)

    def liberar_imagen(self, img):
        self.lib.liberar_imagen(ctypes.byref(img))


class AppTransformacionesAlfa:
    MAX_IMAGENES = 10

    def __init__(self, root, motor, dir_salida):
        self.root = root
        self.motor = motor
        self.dir_salida = dir_salida

        self.root.title("PX Transform - Procesamiento Paralelo BMP")
        self.root.geometry("1280x800")
        self.root.configure(bg="#2b2b2b")

        self.rutas_imagenes = []
        self.datos_lote = {}
        self.botones_trans = {}
        self.vars_check = {}
        self.var_todas = tk.BooleanVar(value=False)
        self.trans_activa = tk.StringVar(value=MotorTransformacionesC.FUNCIONES[0][0])

        self.construir_menu()
        self.construir_ui()

    def construir_menu(self):
        menubar = tk.Menu(self.root)
        menu_ayuda = tk.Menu(menubar, tearoff=0)
        menu_ayuda.add_command(
            label="Instrucciones de uso",
            command=lambda: messagebox.showinfo(
                "Ayuda",
                "1. Agrega hasta 10 imágenes BMP.\n"
                "2. Marca las transformaciones deseadas (o 'Todas').\n"
                "3. Ajusta el tamaño de Kernel gris y Kernel color si usarás desenfoque.\n"
                "4. Presiona 'Ejecutar y Guardar Automáticamente'.\n\n"
                f"Carpeta de guardado automático:\n{self.dir_salida}",
            ),
        )
        menu_ayuda.add_command(label="Acerca de", command=self.mostrar_acerca_de)
        menubar.add_cascade(label="Ayuda", menu=menu_ayuda)
        self.root.config(menu=menubar)

    def mostrar_acerca_de(self):
        messagebox.showinfo(
            "Acerca de PX Transform",
            "Procesamiento Paralelo de Imágenes BMP\n\n"
            "Integrantes:\n"
            "• Christopher Franz Garcia Rodriguez\n"
            "• LevAzrael Pasaflores Retana\n"
            "• Paola Garcia Llaguno Nava\n\n"
            f"Hilos configurados en C (NUM_HILOS): {self.motor.hilos_c}\n"
            f"Backend: {self.motor.ruta_lib}",
        )

    def construir_ui(self):
        # Barra de estado inferior
        barra_estado = tk.Frame(self.root, bg="#1e1e1e", padx=12, pady=4)
        barra_estado.pack(side=tk.BOTTOM, fill=tk.X)
        tk.Label(
            barra_estado,
            text=f"Backend C cargado en: {self.motor.ruta_lib}",
            bg="#1e1e1e",
            fg="#888888",
            font=("Consolas", 8),
        ).pack(side=tk.LEFT)

        panel_izq = tk.Frame(self.root, width=360, bg="#333333", padx=15, pady=12)
        panel_izq.pack(side=tk.LEFT, fill=tk.Y)
        panel_izq.pack_propagate(False)

        # Cabecera con botón Acerca de
        top_izq = tk.Frame(panel_izq, bg="#333333")
        top_izq.pack(fill=tk.X, pady=(0, 10))
        tk.Label(
            top_izq,
            text="PX TRANSFORM",
            font=("Segoe UI", 14, "bold"),
            bg="#333333",
            fg="#00d4ff",
        ).pack(side=tk.LEFT)
        tk.Button(
            top_izq,
            text="Acerca de",
            bg="#444444",
            fg="#dddddd",
            font=("Segoe UI", 8),
            relief=tk.FLAT,
            padx=8,
            command=self.mostrar_acerca_de,
        ).pack(side=tk.RIGHT)

        # 1. Carga de imágenes (hasta 10 BMP)
        frame_btns_carga = tk.Frame(panel_izq, bg="#333333")
        frame_btns_carga.pack(fill=tk.X, pady=2)
        tk.Button(
            frame_btns_carga,
            text="📂 Agregar BMP (Máx. 10)",
            bg="#007acc",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            command=self.cargar_lote,
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))
        tk.Button(
            frame_btns_carga,
            text="🗑️ Limpiar",
            bg="#555555",
            fg="white",
            font=("Segoe UI", 9),
            command=self.limpiar_todo,
        ).pack(side=tk.RIGHT, padx=(3, 0))

        self.lbl_cola = tk.Label(
            panel_izq,
            text=f"Imágenes en cola (0 / {self.MAX_IMAGENES}):",
            bg="#333333",
            fg="#cccccc",
            font=("Segoe UI", 9),
        )
        self.lbl_cola.pack(anchor="w", pady=(6, 2))

        self.lista_archivos = tk.Listbox(
            panel_izq,
            height=6,
            bg="#1e1e1e",
            fg="white",
            selectbackground="#007acc",
            borderwidth=0,
            exportselection=False,
        )
        self.lista_archivos.pack(fill=tk.X, pady=2)
        self.lista_archivos.bind("<<ListboxSelect>>", self.al_seleccionar_imagen)

        frame_nav = tk.Frame(panel_izq, bg="#333333")
        frame_nav.pack(fill=tk.X, pady=(4, 6))
        tk.Button(
            frame_nav,
            text="◀ Anterior",
            bg="#444444",
            fg="white",
            command=lambda: self.mover_seleccion(-1),
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))
        tk.Button(
            frame_nav,
            text="Siguiente ▶",
            bg="#444444",
            fg="white",
            command=lambda: self.mover_seleccion(1),
        ).pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=(3, 0))

        # 2. Selección múltiple de transformaciones
        tk.Frame(panel_izq, height=1, bg="#555555").pack(fill=tk.X, pady=6)
        tk.Label(
            panel_izq,
            text="Transformaciones a ejecutar:",
            bg="#333333",
            fg="#00d4ff",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(2, 4))

        frame_checks = tk.Frame(panel_izq, bg="#2b2b2b", padx=8, pady=6)
        frame_checks.pack(fill=tk.X)

        tk.Checkbutton(
            frame_checks,
            text="Todas las transformaciones",
            variable=self.var_todas,
            bg="#2b2b2b",
            fg="#ffffff",
            selectcolor="#1e1e1e",
            activebackground="#2b2b2b",
            activeforeground="white",
            font=("Segoe UI", 9, "bold"),
            command=self.toggle_todas,
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))

        for idx, (clave, etiqueta) in enumerate(MotorTransformacionesC.FUNCIONES):
            var = tk.BooleanVar(value=(idx == 0))
            self.vars_check[clave] = var
            fila = (idx // 2) + 1
            col = idx % 2
            tk.Checkbutton(
                frame_checks,
                text=etiqueta,
                variable=var,
                bg="#2b2b2b",
                fg="#cccccc",
                selectcolor="#1e1e1e",
                activebackground="#2b2b2b",
                activeforeground="white",
                font=("Segoe UI", 8),
                command=lambda c=clave: self.al_cambiar_checkbox(c),
            ).grid(row=fila, column=col, sticky="w", padx=(0, 6), pady=1)

        # 3. Kernels de desenfoque (funcionales en C)
        lf_kernels = tk.LabelFrame(
            panel_izq,
            text=" Kernels de desenfoque ",
            bg="#2b2b2b",
            fg="#00d4ff",
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=6,
        )
        lf_kernels.pack(fill=tk.X, pady=(8, 4))

        self.var_kernel_gris = tk.IntVar(value=27)
        self.var_kernel_color = tk.IntVar(value=27)

        fila_kg = tk.Frame(lf_kernels, bg="#2b2b2b")
        fila_kg.pack(fill=tk.X, pady=2)
        tk.Label(
            fila_kg, text="Kernel gris:", bg="#2b2b2b", fg="#cccccc", font=("Segoe UI", 9)
        ).pack(side=tk.LEFT)
        tk.Spinbox(
            fila_kg,
            from_=1,
            to=99,
            increment=2,
            textvariable=self.var_kernel_gris,
            width=10,
            bg="#1e1e1e",
            fg="white",
            buttonbackground="#444444",
            relief=tk.FLAT,
        ).pack(side=tk.RIGHT)

        fila_kc = tk.Frame(lf_kernels, bg="#2b2b2b")
        fila_kc.pack(fill=tk.X, pady=2)
        tk.Label(
            fila_kc, text="Kernel color:", bg="#2b2b2b", fg="#cccccc", font=("Segoe UI", 9)
        ).pack(side=tk.LEFT)
        tk.Spinbox(
            fila_kc,
            from_=1,
            to=99,
            increment=2,
            textvariable=self.var_kernel_color,
            width=10,
            bg="#1e1e1e",
            fg="white",
            buttonbackground="#444444",
            relief=tk.FLAT,
        ).pack(side=tk.RIGHT)

        # 4. Ejecución y guardado automático
        tk.Button(
            panel_izq,
            text="⚙️ Ejecutar y Guardar Automáticamente",
            bg="#28a745",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            pady=6,
            command=self.procesar_y_guardar_auto,
        ).pack(fill=tk.X, pady=(8, 4))

        self.progreso = ttk.Progressbar(panel_izq, orient="horizontal", mode="determinate")
        self.progreso.pack(fill=tk.X, pady=4)

        self.lbl_tiempo_total = tk.Label(
            panel_izq,
            text="Tiempo total en ejecutar: --",
            bg="#333333",
            fg="#00ff66",
            font=("Consolas", 9, "bold"),
        )
        self.lbl_tiempo_total.pack(anchor="w", pady=(2, 2))

        # 5. Información fija del backend en C
        tk.Frame(panel_izq, height=1, bg="#555555").pack(fill=tk.X, pady=6)
        tk.Label(
            panel_izq,
            text="PARÁMETROS DE EJECUCIÓN (C / OpenMP)",
            font=("Segoe UI", 8, "bold"),
            bg="#333333",
            fg="#ffaa00",
        ).pack(anchor="w")

        tk.Label(
            panel_izq,
            text=f"• Hilos configurados en .c: {self.motor.hilos_c}",
            bg="#333333",
            fg="#dddddd",
            font=("Consolas", 9),
        ).pack(anchor="w", pady=(4, 1))

        tk.Label(
            panel_izq,
            text=f"• Guardado automático en:\n  {self.dir_salida}",
            bg="#333333",
            fg="#aaaaaa",
            font=("Consolas", 8),
            justify=tk.LEFT,
            wraplength=330,
        ).pack(anchor="w", pady=(2, 0))

        # ================= PANEL DERECHO: VISORES Y TELEMETRÍA =================
        panel_der = tk.Frame(self.root, bg="#2b2b2b", padx=15, pady=12)
        panel_der.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH)

        frame_selector_trans = tk.LabelFrame(
            panel_der,
            text=" Previsualizar Transformación en Imagen Actual ([✓] = guardada) ",
            bg="#1e1e1e",
            fg="#cccccc",
            font=("Segoe UI", 9),
            padx=8,
            pady=6,
        )
        frame_selector_trans.pack(fill=tk.X, pady=(0, 10))

        for idx, (clave, _) in enumerate(MotorTransformacionesC.FUNCIONES):
            fila = idx // 4
            col = idx % 4
            btn = tk.Button(
                frame_selector_trans,
                text=f"[ ] {clave}",
                bg="#2d2d2d",
                fg="#bbbbbb",
                font=("Consolas", 9),
                relief=tk.FLAT,
                command=lambda t=clave: self.seleccionar_transformacion(t),
            )
            btn.grid(row=fila, column=col, sticky="ew", padx=3, pady=2)
            frame_selector_trans.columnconfigure(col, weight=1)
            self.botones_trans[clave] = btn

        frame_visores = tk.Frame(panel_der, bg="#2b2b2b")
        frame_visores.pack(expand=True, fill=tk.BOTH)

        frame_orig = tk.LabelFrame(
            frame_visores,
            text=" Imagen Original ",
            bg="#1e1e1e",
            fg="#cccccc",
            font=("Segoe UI", 10),
        )
        frame_orig.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=(0, 5))
        self.lbl_orig = tk.Label(
            frame_orig, text="Selecciona una imagen BMP", bg="#1e1e1e", fg="#666666"
        )
        self.lbl_orig.pack(expand=True)

        frame_proc = tk.LabelFrame(
            frame_visores,
            text=" Resultado Transformación ",
            bg="#1e1e1e",
            fg="#00d4ff",
            font=("Segoe UI", 10),
        )
        frame_proc.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH, padx=(5, 0))
        self.lbl_proc = tk.Label(
            frame_proc, text="Sin procesar", bg="#1e1e1e", fg="#666666"
        )
        self.lbl_proc.pack(expand=True)

        frame_consola = tk.LabelFrame(
            panel_der,
            text=" Tiempos de Ejecución en C (OpenMP) ",
            bg="#1e1e1e",
            fg="#cccccc",
            height=150,
        )
        frame_consola.pack(fill=tk.X, pady=(10, 0))
        frame_consola.pack_propagate(False)

        self.txt_logs = tk.Text(
            frame_consola,
            bg="#141414",
            fg="#00ff66",
            font=("Consolas", 9),
            borderwidth=0,
            padx=10,
            pady=10,
        )
        self.txt_logs.pack(expand=True, fill=tk.BOTH)
        self.log(f"Motor C inicializado | Hilos configurados en .c: {self.motor.hilos_c}")
        self.actualizar_estado_botones_trans()

    def log(self, mensaje):
        self.txt_logs.insert(tk.END, mensaje + "\n")
        self.txt_logs.see(tk.END)

    def toggle_todas(self):
        estado = self.var_todas.get()
        for var in self.vars_check.values():
            var.set(estado)

    def al_cambiar_checkbox(self, clave):
        if self.vars_check[clave].get():
            self.seleccionar_transformacion(clave)
        self.var_todas.set(all(v.get() for v in self.vars_check.values()))

    def limpiar_lote(self):
        for entrada in self.datos_lote.values():
            try:
                self.motor.liberar_imagen(entrada["img"])
            except Exception:
                pass
        self.datos_lote.clear()

    def limpiar_todo(self):
        self.limpiar_lote()
        self.rutas_imagenes.clear()
        self.lista_archivos.delete(0, tk.END)
        self.lbl_cola.config(text=f"Imágenes en cola (0 / {self.MAX_IMAGENES}):")
        self.lbl_orig.config(image="", text="Selecciona una imagen BMP")
        self.lbl_orig.image = None
        self.lbl_proc.config(image="", text="Sin procesar")
        self.lbl_proc.image = None
        self.progreso["value"] = 0
        self.lbl_tiempo_total.config(text="Tiempo total en ejecutar: --")
        self.actualizar_estado_botones_trans()
        self.log("-> Lista de imágenes limpiada.")

    def cargar_lote(self):
        archivos = filedialog.askopenfilenames(
            title="Seleccionar hasta 10 imágenes BMP",
            filetypes=[("Imágenes BMP", "*.bmp *.BMP")],
        )
        if not archivos:
            return

        if len(archivos) > self.MAX_IMAGENES:
            messagebox.showwarning(
                "Límite de imágenes",
                f"Se seleccionaron {len(archivos)} archivos. Solo se cargarán los primeros {self.MAX_IMAGENES}.",
            )
            archivos = archivos[: self.MAX_IMAGENES]

        self.limpiar_lote()
        self.rutas_imagenes = list(archivos)
        self.lista_archivos.delete(0, tk.END)
        self.progreso["value"] = 0
        self.lbl_tiempo_total.config(text="Tiempo total en ejecutar: --")

        cargadas = 0
        for ruta in self.rutas_imagenes:
            nombre = os.path.basename(ruta)
            try:
                img_c = self.motor.cargar_bmp(ruta)
                self.datos_lote[nombre] = {
                    "ruta": ruta,
                    "img": img_c,
                    "resultados": {},
                }
                self.lista_archivos.insert(tk.END, nombre)
                cargadas += 1
            except Exception as e:
                self.log(f"[ERROR carga] {nombre}: {e}")

        self.lbl_cola.config(text=f"Imágenes en cola ({cargadas} / {self.MAX_IMAGENES}):")
        if cargadas > 0:
            self.lista_archivos.select_set(0)
            self.lista_archivos.activate(0)
            self.al_seleccionar_imagen(None)
        self.log(f"-> {cargadas} imagen(es) BMP cargada(s) en memoria.")

    def obtener_nombre_seleccionado(self):
        sel = self.lista_archivos.curselection()
        if not sel:
            return None
        idx = sel[0]
        if idx >= len(self.rutas_imagenes):
            return None
        return os.path.basename(self.rutas_imagenes[idx])

    def mover_seleccion(self, delta):
        total = len(self.rutas_imagenes)
        if total == 0:
            return
        sel = self.lista_archivos.curselection()
        actual = sel[0] if sel else 0
        nuevo = max(0, min(total - 1, actual + delta))
        self.lista_archivos.selection_clear(0, tk.END)
        self.lista_archivos.select_set(nuevo)
        self.lista_archivos.activate(nuevo)
        self.lista_archivos.see(nuevo)
        self.al_seleccionar_imagen(None)

    def seleccionar_transformacion(self, clave_trans):
        self.trans_activa.set(clave_trans)
        self.actualizar_estado_botones_trans()
        self.refrescar_visor_procesada()

    def actualizar_estado_botones_trans(self):
        nombre_img = self.obtener_nombre_seleccionado()
        activa = self.trans_activa.get()
        res_img = (
            self.datos_lote[nombre_img]["resultados"]
            if nombre_img and nombre_img in self.datos_lote
            else {}
        )

        for clave, btn in self.botones_trans.items():
            hecha = clave in res_img
            marca = "✓" if hecha else " "
            es_activa = clave == activa
            btn.config(
                text=f"[{marca}] {clave}",
                bg="#007acc" if es_activa else ("#233d29" if hecha else "#2d2d2d"),
                fg="white" if es_activa else ("#7dff9b" if hecha else "#bbbbbb"),
            )

    def buffer_a_pil(self, img_c, pix_ptr):
        ancho = int(img_c.ancho)
        alto = int(img_c.alto)
        bpp = int(img_c.bpp)
        stride = int(img_c.stride)
        raw = bytes(
            ctypes.cast(pix_ptr, ctypes.POINTER(ctypes.c_ubyte * (stride * alto))).contents
        )
        modo_raw = "BGRX" if bpp == 4 else "BGR"
        return Image.frombuffer("RGB", (ancho, alto), raw, "raw", modo_raw, stride, -1)

    def renderizar_pil(self, img_pil, label):
        copia = img_pil.copy()
        copia.thumbnail((420, 420))
        img_tk = ImageTk.PhotoImage(copia)
        label.config(image=img_tk, text="")
        label.image = img_tk

    def refrescar_visor_procesada(self):
        nombre_img = self.obtener_nombre_seleccionado()
        clave = self.trans_activa.get()

        if not nombre_img or nombre_img not in self.datos_lote:
            self.lbl_proc.config(image="", text="Sin procesar")
            self.lbl_proc.image = None
            return

        res_dict = self.datos_lote[nombre_img]["resultados"]
        if clave in res_dict:
            dst_ptr, _ = res_dict[clave]
            img_c = self.datos_lote[nombre_img]["img"]
            img_proc = self.buffer_a_pil(img_c, dst_ptr)
            self.renderizar_pil(img_proc, self.lbl_proc)
        else:
            self.lbl_proc.config(
                image="", text=f"'{clave}' no procesada para {nombre_img}"
            )
            self.lbl_proc.image = None

    def al_seleccionar_imagen(self, event):
        nombre_img = self.obtener_nombre_seleccionado()
        if not nombre_img or nombre_img not in self.datos_lote:
            return

        ruta = self.datos_lote[nombre_img]["ruta"]
        try:
            img_orig = Image.open(ruta).convert("RGB")
            self.renderizar_pil(img_orig, self.lbl_orig)
        except Exception as e:
            self.lbl_orig.config(image="", text=f"Error: {e}")
            self.lbl_orig.image = None

        self.actualizar_estado_botones_trans()
        self.refrescar_visor_procesada()

    def procesar_y_guardar_auto(self):
        if not self.datos_lote:
            messagebox.showwarning("Cola vacía", "Carga al menos una imagen BMP primero.")
            return

        seleccionadas = [
            clave
            for clave, _ in MotorTransformacionesC.FUNCIONES
            if self.vars_check[clave].get()
        ]
        if not seleccionadas:
            messagebox.showwarning(
                "Sin selección", "Marca al menos una transformación antes de ejecutar."
            )
            return

        try:
            k_gris = max(1, int(self.var_kernel_gris.get()))
            k_color = max(1, int(self.var_kernel_color.get()))
        except ValueError:
            messagebox.showerror("Valor inválido", "Los tamaños de kernel deben ser números enteros.")
            return

        nombres_imgs = [
            os.path.basename(r)
            for r in self.rutas_imagenes
            if os.path.basename(r) in self.datos_lote
        ]
        total_pasos = len(nombres_imgs) * len(seleccionadas)
        self.progreso["maximum"] = max(1, total_pasos)
        self.progreso["value"] = 0

        os.makedirs(self.dir_salida, exist_ok=True)
        paso = 0
        tiempo_total_c = 0.0

        for clave in seleccionadas:
            subcarpeta = os.path.join(self.dir_salida, clave)
            os.makedirs(subcarpeta, exist_ok=True)

            kernel_actual = k_color if clave == "blur_color" else (k_gris if clave == "blur_bn" else 0)
            info_kernel = f" | Kernel: {kernel_actual}x{kernel_actual}" if kernel_actual > 0 else ""

            t_inicio_c = time.perf_counter()
            for nombre in nombres_imgs:
                entrada = self.datos_lote[nombre]
                img_c = entrada["img"]
                dst_ptr, dst_buf = self.motor.crear_destino(img_c)
                self.motor.transformar(clave, img_c, dst_ptr, kernel=kernel_actual)
                entrada["resultados"][clave] = (dst_ptr, dst_buf)

                paso += 1
                self.progreso["value"] = paso
                self.root.update_idletasks()
            tiempo_c = time.perf_counter() - t_inicio_c
            tiempo_total_c += tiempo_c

            for nombre in nombres_imgs:
                entrada = self.datos_lote[nombre]
                dst_ptr, _ = entrada["resultados"][clave]
                self.motor.guardar_bmp(
                    os.path.join(subcarpeta, nombre), entrada["img"], dst_ptr
                )

            self.log(
                f"[{clave}] {len(nombres_imgs)} img(s){info_kernel} | Tiempo en C: {tiempo_c:.4f}s | "
                f"Hilos (.c): {self.motor.hilos_c} -> Guardado automático OK"
            )

        self.lbl_tiempo_total.config(text=f"Tiempo total en ejecutar: {tiempo_total_c:.4f}s")
        self.seleccionar_transformacion(seleccionadas[0])
        self.log(
            f"✔ Tiempo total de procesamiento en C ({len(seleccionadas)} transf.): "
            f"{tiempo_total_c:.4f}s | Hilos (.c): {self.motor.hilos_c}"
        )
        self.log(f"✔ Archivos guardados automáticamente en: {self.dir_salida}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ruta_dll = os.path.join(base_dir, "px_transform.dll")
    carpeta_salida = os.path.join(base_dir, "resultados_gui")

    motor = MotorTransformacionesC(ruta_dll)

    root = tk.Tk()
    app = AppTransformacionesAlfa(root, motor, carpeta_salida)
    root.mainloop()
    app.limpiar_lote()
