# --------------- Динамічна модель конвеєрної лінії з виробництва іграшок звірів (3D Computer Vision) ---------------

'''
Функціонал (ЛР №9, варіант 3): динамічна 3D-модель конвеєрної лінії з виробництва іграшок звірів для
формування модельного Dataset з метою навчання нейромережі розпізнавання об'єктів.

Сцена: об'єкти (іграшки 4 класів - ведмедик, зайчик, каченя, порося) з випадковими кольором, розміром,
пропорціями та орієнтацією; конвеєрна стрічка з роликами, рамою та порталом; світло (точкове джерело,
фонове освітлення); спостерігач (камера з параметрами висоти, азимуту та відстані).

Режими:
    python main.py              - анімація конвеєра у вікні OpenGL:
                                  стрілки - рух камери, L - положення світла, B - рамки розмітки, H - тіні,
                                  S - знімок у results/, пробіл - пауза, Esc - вихід;
    python main.py --dataset N  - генерація N кадрів датасету з випадковим світлом і ракурсом:
                                  dataset/images/*.jpg, dataset/labels/*.txt (формат YOLO), dataset/masks/*.png;
                                  дослідження: впливу світла та ракурсу, точності розмітки, придатності датасету.

Package            Version
------------------ -----------
PyOpenGL           3.1.10
numpy              1.26.4
opencv-python      4.8.0.76
matplotlib         3.11.2
'''

import os
import sys
import time
from math import cos, radians, sin
from random import choice, randint, seed, shuffle, uniform

import cv2
import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')
DATASET = os.path.join(HERE, 'dataset')

WIDTH, HEIGHT = 640, 480
BELT_X, BELT_Z = 9.0, 1.6                  # половина довжини та ширини стрічки
SPEED = 0.04                               # швидкість стрічки за кадр
CLASSES = ['bear', 'rabbit', 'duck', 'pig']
NAMES = ['ведмедик', 'зайчик', 'каченя', 'порося']
PALETTE = [[(0.55, 0.33, 0.16), (0.85, 0.7, 0.5), (0.6, 0.6, 0.62), (0.95, 0.95, 0.92), (0.3, 0.45, 0.8)],
           [(0.92, 0.92, 0.92), (0.75, 0.75, 0.78), (0.95, 0.75, 0.85), (0.6, 0.5, 0.4), (0.55, 0.8, 0.95)],
           [(1.0, 0.85, 0.1), (1.0, 0.95, 0.5), (0.95, 0.6, 0.15), (0.9, 0.9, 0.9), (0.4, 0.75, 0.4)],
           [(1.0, 0.65, 0.7), (0.95, 0.5, 0.55), (0.98, 0.8, 0.75), (0.75, 0.55, 0.85), (0.6, 0.85, 0.6)]]
BOX = [(-0.6, 0.0, -0.65, 0.65, 1.8, 0.65),   # габарити класів у локальних координатах: x0, y0, z0, x1, y1, z1
       (-0.55, 0.0, -0.5, 0.5, 2.0, 0.5),
       (-0.75, 0.0, -0.5, 0.85, 1.25, 0.5),
       (-0.75, 0.0, -0.5, 1.05, 1.05, 0.5)]
BLACK = (0.05, 0.05, 0.05)


class Scene:
    '''Стан сцени: іграшки на стрічці, камера (спостерігач), світло.'''
    toys = []
    shift = 0.0                 # зсув смуг стрічки - видимий рух
    made = 0                    # виготовлено іграшок
    next_gap = 3.0
    cam = dict(dist=17.0, elev=35.0, azim=0.0, look=0.0)
    light = [6.0, 12.0, 8.0, 1.0]
    ambient = 0.25
    boxes = False
    shadows = True
    bag = []                    # черга класів - рівномірний випуск іграшок усіх класів
    paused = False
    quadric = None


# ----------------------------------- геометричні примітиви --------------------------------------------
def material(color, shininess=30):
    glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE, (*color, 1))
    glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, (0.3, 0.3, 0.3, 1))
    glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, shininess)


def ellipsoid(x, y, z, rx, ry, rz, color):
    '''Еліпсоїд - сфера, масштабована по осях.'''
    material(color)
    glPushMatrix()
    glTranslatef(x, y, z)
    glScalef(rx, ry, rz)
    gluSphere(Scene.quadric, 1.0, 24, 16)
    glPopMatrix()


def cylinder(x, y, z, r1, r2, h, color, rot=(0, 0, 0, 0)):
    '''Циліндр / конус уздовж осі z (після повороту rot), закритий дисками.'''
    material(color)
    glPushMatrix()
    glTranslatef(x, y, z)
    if rot[0]:
        glRotatef(*rot)
    gluCylinder(Scene.quadric, r1, r2, h, 20, 1)
    glPushMatrix()
    glRotatef(180, 1, 0, 0)
    gluDisk(Scene.quadric, 0, r1, 20, 1)
    glPopMatrix()
    glTranslatef(0, 0, h)
    gluDisk(Scene.quadric, 0, r2, 20, 1)
    glPopMatrix()


def box(x0, y0, z0, x1, y1, z1, color):
    '''Паралелепіпед за двома кутами (з нормалями граней).'''
    material(color, 10)
    faces = [((0, 0, 1), [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]),
             ((0, 0, -1), [(x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)]),
             ((0, 1, 0), [(x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)]),
             ((0, -1, 0), [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)]),
             ((1, 0, 0), [(x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)]),
             ((-1, 0, 0), [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)])]
    glBegin(GL_QUADS)
    for n, vs in faces:
        glNormal3f(*n)
        for v in vs:
            glVertex3f(*v)
    glEnd()


# ----------------------------------- іграшки звірів (локальні координати, «обличчям» до +x) ----------------
def eyes(x, y, dz, r=0.045):
    ellipsoid(x, y, dz, r, r, r, BLACK)
    ellipsoid(x, y, -dz, r, r, r, BLACK)


def bear(c, c2, k):
    ellipsoid(0, 0.6, 0, 0.5 * k, 0.6, 0.45 * k, c)                 # тулуб
    ellipsoid(0.05, 1.38, 0, 0.38, 0.36, 0.38, c)                   # голова
    for dz in (0.27, -0.27):
        ellipsoid(0.0, 1.68, dz, 0.13, 0.13, 0.08, c)               # вуха
        ellipsoid(0.15, 0.8, dz * 1.7, 0.17, 0.17, 0.17, c)         # лапи
        ellipsoid(0.25, 0.16, dz, 0.2, 0.16, 0.18, c)               # ноги
    ellipsoid(0.38, 1.32, 0, 0.15, 0.12, 0.15, c2)                  # мордочка
    ellipsoid(0.52, 1.36, 0, 0.05, 0.04, 0.06, BLACK)               # ніс
    eyes(0.36, 1.48, 0.13)


def rabbit(c, c2, k):
    ellipsoid(0, 0.5, 0, 0.42 * k, 0.5, 0.4 * k, c)
    ellipsoid(0.08, 1.18, 0, 0.32, 0.3, 0.3, c)
    for dz in (0.13, -0.13):
        ellipsoid(0.02, 1.68, dz, 0.08, 0.32, 0.11, c)              # довгі вуха
        ellipsoid(0.03, 1.68, dz, 0.04, 0.26, 0.07, c2)
        ellipsoid(0.3, 0.12, dz * 1.8, 0.22, 0.1, 0.12, c)
    ellipsoid(-0.42, 0.42, 0, 0.12, 0.12, 0.12, (1, 1, 1))          # хвостик
    ellipsoid(0.38, 1.12, 0, 0.05, 0.04, 0.05, c2)
    eyes(0.33, 1.26, 0.12)


def duck(c, c2, k):
    ellipsoid(0, 0.38, 0, 0.62 * k, 0.38, 0.42 * k, c)
    ellipsoid(-0.55, 0.52, 0, 0.2, 0.12, 0.15, c)                   # хвіст
    ellipsoid(0.36, 0.92, 0, 0.29, 0.28, 0.28, c)
    ellipsoid(0.66, 0.86, 0, 0.2, 0.06, 0.12, (1.0, 0.45, 0.05))    # дзьоб
    for dz in (0.36, -0.36):
        ellipsoid(-0.05, 0.42, dz, 0.35, 0.18, 0.06, c2)            # крила
    eyes(0.55, 1.0, 0.13)


def pig(c, c2, k):
    ellipsoid(0, 0.55, 0, 0.65 * k, 0.42, 0.42 * k, c)
    ellipsoid(0.6, 0.68, 0, 0.32, 0.3, 0.3, c)
    cylinder(0.84, 0.64, 0, 0.13, 0.13, 0.12, c2, (90, 0, 1, 0))     # п'ятачок
    for dz in (0.17, -0.17):
        cylinder(0.62, 0.92, dz, 0.1, 0.0, 0.18, c, (-90, 1, 0, 0))  # вушка-конуси
        for dx in (0.35, -0.35):
            cylinder(dx, 0.0, dz * 1.3, 0.09, 0.09, 0.25, c, (-90, 1, 0, 0))   # ноги
    ellipsoid(-0.66, 0.62, 0, 0.06, 0.06, 0.06, c2)
    eyes(0.82, 0.8, 0.12)


DRAW = [bear, rabbit, duck, pig]


def random_toy(x):
    '''Випадкова іграшка: клас, колір, розмір, пропорції, орієнтація; геометрія компілюється у display list.'''
    if not Scene.bag:
        Scene.bag = [0, 1, 2, 3]
        shuffle(Scene.bag)
    cls = Scene.bag.pop()
    base = choice(PALETTE[cls])
    c = tuple(min(1.0, max(0.0, v + uniform(-0.08, 0.08))) for v in base)
    c2 = tuple(min(1.0, v * 0.6 + 0.4) for v in c)
    toy = dict(cls=cls, x=x, z=uniform(-0.7, 0.7), yaw=uniform(0, 360), s=uniform(0.75, 1.15), k=uniform(0.9, 1.12))
    toy['list'] = glGenLists(1)
    glNewList(toy['list'], GL_COMPILE)
    DRAW[cls](c, c2, toy['k'])
    glEndList()
    return toy


def place(toy):
    '''Матриця моделі іграшки: зсув уздовж стрічки, поворот навколо вертикалі, масштаб.'''
    glTranslatef(toy['x'], 0.12, toy['z'])
    glRotatef(toy['yaw'], 0, 1, 0)
    glScalef(toy['s'], toy['s'], toy['s'])


# ----------------------------------- конвеєрна лінія --------------------------------------------
def conveyor():
    box(-14, -3.0, -8, 14, -2.95, 8, (0.55, 0.57, 0.6))                         # підлога цеху
    glStencilFunc(GL_ALWAYS, 1, 0xFF)                                            # стрічка позначається в буфері трафарету
    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE)
    box(-BELT_X, -0.1, -BELT_Z, BELT_X, 0.1, BELT_Z, (0.12, 0.12, 0.13))         # стрічка
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP)
    material((0.3, 0.3, 0.32), 5)                                                # поперечні смуги - рух стрічки
    glBegin(GL_QUADS)
    glNormal3f(0, 1, 0)
    x = -BELT_X + Scene.shift % 1.0
    while x < BELT_X - 0.15:
        for v in ((x, 0.101, BELT_Z), (x + 0.12, 0.101, BELT_Z), (x + 0.12, 0.101, -BELT_Z), (x, 0.101, -BELT_Z)):
            glVertex3f(*v)
        x += 1.0
    glEnd()
    for dz in (BELT_Z + 0.15, -BELT_Z - 0.15):
        box(-BELT_X, -0.25, dz - 0.12, BELT_X, 0.35, dz + 0.12, (0.2, 0.45, 0.75))   # бортики рами
        for x in (-BELT_X + 0.5, 0, BELT_X - 0.5):
            box(x - 0.15, -2.95, dz - 0.15, x + 0.15, -0.25, dz + 0.15, (0.35, 0.35, 0.38))   # опори
    for x in (-BELT_X, BELT_X):
        cylinder(x, 0, -BELT_Z, 0.22, 0.22, 2 * BELT_Z, (0.7, 0.7, 0.72))          # ролики
    box(-BELT_X - 0.3, 0.35, -BELT_Z - 0.3, -BELT_X + 1.8, 3.6, -BELT_Z, (0.85, 0.55, 0.15))   # бункер-формувальник
    box(-BELT_X - 0.3, 3.6, -BELT_Z - 0.3, -BELT_X + 1.8, 3.9, BELT_Z + 0.3, (0.85, 0.55, 0.15))
    for dz in (BELT_Z + 0.3, -BELT_Z - 0.3):
        box(2.3, 0.35, dz - 0.1, 2.5, 3.3, dz + 0.1, (0.75, 0.2, 0.2))             # портал контролю якості
    box(2.3, 3.3, -BELT_Z - 0.4, 2.5, 3.5, BELT_Z + 0.4, (0.75, 0.2, 0.2))


def setup_view():
    '''Спостерігач: перспективна проєкція та положення камери у сферичних координатах.'''
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45, WIDTH / HEIGHT, 1, 80)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    c = Scene.cam
    e, a = radians(c['elev']), radians(c['azim'])
    x0 = c.get('look', 0.0)
    gluLookAt(x0 + c['dist'] * cos(e) * sin(a), c['dist'] * sin(e), c['dist'] * cos(e) * cos(a), x0, 0.5, 0, 0, 1, 0)
    glLightfv(GL_LIGHT0, GL_POSITION, Scene.light)
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, (Scene.ambient, Scene.ambient, Scene.ambient, 1))


def shadow_matrix(light, h=0.1):
    '''Матриця проєкції на площину стрічки y = h з точкового джерела світла: M = (P·L)·I − L·Pᵀ.'''
    L = np.array(light, float)
    P = np.array([0.0, 1.0, 0.0, -h])
    M = P.dot(L) * np.eye(4) - np.outer(L, P)
    return M.T.astype(np.float32).ravel()           # OpenGL зберігає матриці за стовпцями


def shadows():
    '''Тіні іграшок на стрічці: «сплющені» іграшки напівпрозорим темним кольором лише там, де стрічка
    (трафарет = 1), кожен піксель затіняється один раз (трафарет збільшується).'''
    glDisable(GL_LIGHTING)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glEnable(GL_POLYGON_OFFSET_FILL)
    glPolygonOffset(-2.0, -2.0)
    glStencilFunc(GL_EQUAL, 1, 0xFF)
    glStencilOp(GL_KEEP, GL_KEEP, GL_INCR)
    glColor4f(0.0, 0.0, 0.0, 0.45)
    glPushMatrix()
    glMultMatrixf(shadow_matrix(Scene.light, 0.105))
    for toy in Scene.toys:
        glPushMatrix()
        place(toy)
        glCallList(toy['list'])
        glPopMatrix()
    glPopMatrix()
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP)
    glStencilFunc(GL_ALWAYS, 0, 0xFF)
    glDisable(GL_POLYGON_OFFSET_FILL)
    glDisable(GL_BLEND)
    glEnable(GL_LIGHTING)


def render(mask=False):
    '''Кадр сцени; mask=True - кожна іграшка рівним кольором свого номера без освітлення (маска розмітки).'''
    glClearColor(*((0, 0, 0, 1) if mask else (0.78, 0.84, 0.9, 1)))
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT)
    setup_view()
    if mask:
        glDisable(GL_LIGHTING)
        glColor3f(0, 0, 0)
        glColorMask(False, False, False, False)          # сцена лише в буфер глибини - перекриття враховуються
        conveyor()
        glColorMask(True, True, True, True)
    else:
        glEnable(GL_LIGHTING)
        conveyor()
        if Scene.shadows:
            shadows()
    for i, toy in enumerate(Scene.toys):
        glPushMatrix()
        place(toy)
        if mask:
            glColor3ub(i + 1, 0, 0)
            glDisable(GL_LIGHTING)
            glCallList(toy['list'])                       # кольори матеріалів вимкнені разом з освітленням
        else:
            glCallList(toy['list'])
        glPopMatrix()
    glEnable(GL_LIGHTING)


def step():
    '''Динаміка лінії: рух стрічки та іграшок, випуск нових іграшок, зняття готових з кінця стрічки.'''
    Scene.shift += SPEED
    for toy in Scene.toys:
        toy['x'] += SPEED
    for toy in [t for t in Scene.toys if t['x'] > BELT_X + 0.8]:
        glDeleteLists(toy['list'], 1)
        Scene.toys.remove(toy)
    if not Scene.toys or Scene.toys[-1]['x'] > -BELT_X + 0.9 + Scene.next_gap:
        Scene.toys.append(random_toy(-BELT_X + 0.9))
        Scene.made += 1
        Scene.next_gap = uniform(1.6, 3.2)


def project_boxes():
    '''Рамки розмітки проєкцією 8 кутів габаритного паралелепіпеда кожної іграшки (gluProject).'''
    setup_view()
    proj, view = glGetDoublev(GL_PROJECTION_MATRIX), glGetIntegerv(GL_VIEWPORT)
    res = []
    for toy in Scene.toys:
        glPushMatrix()
        place(toy)
        model = glGetDoublev(GL_MODELVIEW_MATRIX)
        glPopMatrix()
        x0, y0, z0, x1, y1, z1 = BOX[toy['cls']]
        pts = [gluProject(x, y, z, model, proj, view) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
        u = [p[0] for p in pts]
        v = [HEIGHT - p[1] for p in pts]
        res.append((max(0, min(u)), max(0, min(v)), min(WIDTH, max(u)), min(HEIGHT, max(v))))
    return res


def read_frame():
    glReadBuffer(GL_BACK)
    data = glReadPixels(0, 0, WIDTH, HEIGHT, GL_RGB, GL_UNSIGNED_BYTE)
    return cv2.cvtColor(cv2.flip(np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH, 3), 0), cv2.COLOR_RGB2BGR)


def overlay(rects):
    '''Рамки розмітки поверх сцени (2D-накладання).'''
    glDisable(GL_LIGHTING)
    glDisable(GL_DEPTH_TEST)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluOrtho2D(0, WIDTH, HEIGHT, 0)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    for toy, (u0, v0, u1, v1) in zip(Scene.toys, rects):
        glColor3f(*[(1, 0, 0), (0, 0.8, 0), (0, 0, 1), (1, 0, 1)][toy['cls']])
        glBegin(GL_LINE_LOOP)
        for p in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)):
            glVertex2f(*p)
        glEnd()
        glRasterPos2f(u0 + 2, v0 + 12)
        for ch in CLASSES[toy['cls']]:
            glutBitmapCharacter(GLUT_BITMAP_HELVETICA_12, ord(ch))
    glColor3f(0, 0, 0)
    glRasterPos2f(8, 18)
    for ch in 'made: %d  on belt: %d  camera elev %.0f azim %.0f' % (Scene.made, len(Scene.toys),
                                                                     Scene.cam['elev'], Scene.cam['azim']):
        glutBitmapCharacter(GLUT_BITMAP_HELVETICA_12, ord(ch))
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_LIGHTING)


# ----------------------------------- режим анімації --------------------------------------------
def draw():
    if not Scene.paused:
        time.sleep(0.01)
        step()
    render()
    rects = project_boxes() if Scene.boxes else []
    overlay(rects)
    glutSwapBuffers()
    glutPostRedisplay()


def keyboard(key, x, y):
    if key == b'\x1b':
        glutLeaveMainLoop()
    elif key == b' ':
        Scene.paused = not Scene.paused
    elif key in (b'b', b'B'):
        Scene.boxes = not Scene.boxes
    elif key in (b'h', b'H'):
        Scene.shadows = not Scene.shadows
    elif key in (b'l', b'L'):
        positions = [[6.0, 12.0, 8.0, 1.0], [-10.0, 6.0, 4.0, 1.0], [0.0, 14.0, -6.0, 1.0], [10.0, 3.0, 2.0, 1.0]]
        Scene.light = positions[(positions.index(Scene.light) + 1) % 4] if Scene.light in positions else positions[0]
    elif key in (b's', b'S'):
        render()
        cv2.imwrite(os.path.join(RESULTS, 'screenshot_%d.png' % int(time.time())), read_frame())


def special(key, x, y):
    c = Scene.cam
    if key == GLUT_KEY_LEFT:
        c['azim'] -= 5
    elif key == GLUT_KEY_RIGHT:
        c['azim'] += 5
    elif key == GLUT_KEY_UP:
        c['elev'] = min(85, c['elev'] + 5)
    elif key == GLUT_KEY_DOWN:
        c['elev'] = max(5, c['elev'] - 5)


# ----------------------------------- режим формування датасету --------------------------------------------
class Job:
    '''Черга кадрів режиму датасету та накопичені результати.'''
    n = 0
    total = 0
    frame = 0
    iou = []
    stats = []
    t0 = 0.0


def warm_up(steps):
    for _ in range(steps):
        step()


def randomize():
    '''Аугментація: випадкові ракурс спостерігача та положення і сила світла.'''
    Scene.cam = dict(dist=uniform(9.5, 15.0), elev=uniform(22, 65), azim=uniform(-40, 40), look=uniform(-5, 5))
    a, e = radians(uniform(0, 360)), radians(uniform(20, 80))
    Scene.light = [12 * cos(e) * cos(a), 12 * sin(e), 12 * cos(e) * sin(a), 1.0]
    Scene.ambient = uniform(0.12, 0.4)


def mask_boxes():
    '''Точні рамки за маскою: піксельні межі кожної іграшки з урахуванням перекриттів.'''
    render(mask=True)
    m = read_frame()[:, :, 2]
    res = []
    for i in range(len(Scene.toys)):
        ys, xs = np.nonzero(m == i + 1)
        res.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, len(xs)) if len(xs) else None)
    return res, m


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0, w) * max(0, h)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def dataset_frame():
    '''Один кадр датасету: зображення, маска, мітки YOLO (клас, центр і розмір рамки, нормовані).'''
    randomize()
    warm_up(randint(25, 45))
    masks, m = mask_boxes()
    proj = project_boxes()
    render()
    img = read_frame()
    name = 'frame_%04d' % Job.frame
    lines = []
    for toy, mb, pb in zip(Scene.toys, masks, proj):
        if mb is None or mb[4] < 150:                      # іграшка за межами кадру або майже повністю закрита
            continue
        u0, v0, u1, v1, area = mb
        if u0 <= 0 or u1 >= WIDTH:                         # обрізана краєм кадру - не розмічається
            continue
        lines.append('%d %.6f %.6f %.6f %.6f' % (toy['cls'], (u0 + u1) / 2 / WIDTH, (v0 + v1) / 2 / HEIGHT,
                                                 (u1 - u0) / WIDTH, (v1 - v0) / HEIGHT))
        Job.iou.append(iou(mb[:4], pb))
        Job.stats.append((Job.frame, toy['cls'], u0, v0, u1, v1, area))
    cv2.imwrite(os.path.join(DATASET, 'images', name + '.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(os.path.join(DATASET, 'masks', name + '.png'), m)
    with open(os.path.join(DATASET, 'labels', name + '.txt'), 'w') as f:
        f.write('\n'.join(lines))
    Job.frame += 1


def contrast(img, m):
    '''Контраст «іграшки - стрічка навколо»: різниця середньої яскравості пікселів масок іграшок і кільця
    шириною 6 пікселів навколо них.'''
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
    obj = m > 0
    ring = cv2.dilate(obj.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool) & ~obj
    return abs(g[obj].mean() - g[ring].mean()), g[obj].mean()


def research_frames():
    '''Однакова сцена за різного світла, з тінями й без, та з різних ракурсів - вплив умов зйомки.'''
    seed(5)
    warm_up(200)
    out = []
    Scene.cam = dict(dist=11.0, elev=35.0, azim=0.0, look=-2.0)
    m = mask_boxes()[1]
    for title, pos, amb, sh in (('світло спереду-згори', [0, 12, 10, 1], 0.25, True),
                                ('світло збоку', [-12, 5, 0, 1], 0.25, True),
                                ('світло ззаду', [0, 8, -12, 1], 0.25, True),
                                ('слабке фонове світло', [6, 12, 8, 1], 0.08, True),
                                ('без тіней', [-12, 5, 0, 1], 0.25, False)):
        Scene.light, Scene.ambient, Scene.shadows = pos, amb, sh
        render()
        img = read_frame()
        out.append(('light', title, img) + contrast(img, m))
    Scene.light, Scene.ambient, Scene.shadows = [6, 12, 8, 1], 0.25, True
    for title, el in (('висота камери 20°', 20), ('висота камери 45°', 45), ('висота камери 75°', 75)):
        Scene.cam = dict(dist=11.0, elev=el, azim=0.0, look=-2.0)
        boxes, m = mask_boxes()
        render()
        img = read_frame()
        vis = [b for b in boxes if b is not None]
        out.append(('view', title, img, np.mean([b[4] for b in vis]), len(vis)))
    Scene.cam = dict(dist=17.0, elev=35.0, azim=0.0, look=0.0)
    for i in range(3):                                  # динаміка: кадри через 60 кроків стрічки
        render()
        out.append(('motion', 'крок %d' % (60 * i), read_frame()))
        warm_up(60)
    return out


def dataset_draw():
    if Job.frame == 0 and Job.t0 == 0:
        Job.t0 = time.perf_counter()
        Job.research = research_frames()
        Job.t0 = time.perf_counter()
    dataset_frame()
    glutSwapBuffers()
    if Job.frame % 50 == 0:
        print('кадрів: %d / %d' % (Job.frame, Job.total))
    if Job.frame >= Job.total:
        Job.time = time.perf_counter() - Job.t0
        glutLeaveMainLoop()
    else:
        glutPostRedisplay()


def report():
    '''Аналіз сформованого датасету.'''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    st = np.array(Job.stats)
    print('\nДатасет: %d кадрів %dx%d, %d розмічених об\'єктів, %.1f с (%.1f кадр/с)'
          % (Job.frame, WIDTH, HEIGHT, len(st), Job.time, Job.frame / Job.time))
    print('Іграшок виготовлено на лінії: %d' % Scene.made)
    print('%-10s %-9s %-10s %-18s %-18s' % ('клас', 'об\'єктів', 'частка,%', 'сер. рамка, пікс.', 'сер. площа маски'))
    for c in range(4):
        s = st[st[:, 1] == c]
        print('%-10s %-9d %-10.1f %-18s %-18.0f' % (NAMES[c], len(s), 100 * len(s) / len(st),
                                                    '%.0f x %.0f' % ((s[:, 4] - s[:, 2]).mean(), (s[:, 5] - s[:, 3]).mean()),
                                                    s[:, 6].mean()))
    per_frame = np.bincount(st[:, 0].astype(int), minlength=Job.frame)
    print('об\'єктів на кадр: середнє %.2f, мін %d, макс %d' % (per_frame.mean(), per_frame.min(), per_frame.max()))
    v = np.array(Job.iou)
    print('\nТочність розмітки проєкцією габаритів (gluProject) відносно розмітки за маскою:')
    print('IoU: середнє %.3f, медіана %.3f, мін %.3f; частка IoU > 0.7: %.1f %%' % (v.mean(), np.median(v), v.min(),
                                                                                   100 * np.mean(v > 0.7)))

    # кадри з рамками за мітками - перевірка розмітки
    ims = []
    for i in range(4):
        name = 'frame_%04d' % (i * (Job.frame // 4))
        img = cv2.imread(os.path.join(DATASET, 'images', name + '.jpg'))
        for line in open(os.path.join(DATASET, 'labels', name + '.txt')).read().split('\n'):
            if not line:
                continue
            c, x, y, w, h = map(float, line.split())
            p0 = (int((x - w / 2) * WIDTH), int((y - h / 2) * HEIGHT))
            p1 = (int((x + w / 2) * WIDTH), int((y + h / 2) * HEIGHT))
            col = [(0, 0, 255), (0, 160, 0), (255, 0, 0), (255, 0, 255)][int(c)]
            cv2.rectangle(img, p0, p1, col, 2)
            cv2.putText(img, CLASSES[int(c)], (p0[0], p0[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        ims.append(img)
    cv2.imwrite(os.path.join(RESULTS, 'dataset_check.jpg'), np.vstack([np.hstack(ims[:2]), np.hstack(ims[2:])]))

    # однакова сцена: світло і ракурс
    tiles = [cv2.resize(r[2], (427, 320)) for r in Job.research if r[0] == 'light']
    cv2.imwrite(os.path.join(RESULTS, 'light.jpg'), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])]))
    cv2.imwrite(os.path.join(RESULTS, 'shadows.jpg'), np.hstack([tiles[1], tiles[4]]))
    tiles = [cv2.resize(r[2], (427, 320)) for r in Job.research if r[0] == 'view']
    cv2.imwrite(os.path.join(RESULTS, 'view.jpg'), np.hstack(tiles))
    tiles = [cv2.resize(r[2], (427, 320)) for r in Job.research if r[0] == 'motion']
    cv2.imwrite(os.path.join(RESULTS, 'motion.jpg'), np.hstack(tiles))
    print('\nВплив світла (однакова сцена): контраст іграшки / стрічка та яскравість іграшок')
    for r in Job.research:
        if r[0] == 'light':
            print('%-24s контраст %.1f, яскравість іграшок %.0f' % (r[1], r[3], r[4]))
    print('Вплив ракурсу (однакова сцена): середня видима площа іграшки та кількість видимих іграшок')
    for r in Job.research:
        if r[0] == 'view':
            print('%-24s площа %.0f пікс., видимих %d' % (r[1], r[3], r[4]))

    # придатність датасету: класифікатор SVM на вирізаних об'єктах, навчання / перевірка 70 / 30 % кадрів
    hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    f_hog, f_col, labels, frames = [], [], [], []
    for f, c, u0, v0, u1, v1, area in Job.stats:
        img = cv2.imread(os.path.join(DATASET, 'images', 'frame_%04d.jpg' % f))
        crop = cv2.resize(img[int(v0):int(v1), int(u0):int(u1)], (64, 64))
        f_hog.append(hog.compute(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)).ravel())
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
        f_col.append(hist / hist.sum())
        labels.append(int(c))
        frames.append(f)
    labels, frames = np.int32(labels), np.array(frames)
    train = frames < 0.7 * Job.frame
    print('\nПеревірка придатності датасету: лінійний SVM, навчання %d об’єктів (перші 70 %% кадрів), '
          'перевірка %d об’єктів (інші кадри)' % (train.sum(), (~train).sum()))
    best = None
    for title, X in (('форма (HOG)', np.float32(f_hog)), ('колір (гістограма HSV)', np.float32(f_col)),
                     ('форма + колір', np.hstack([np.float32(f_hog), 3 * np.float32(f_col)]))):
        svm = cv2.ml.SVM_create()
        svm.setKernel(cv2.ml.SVM_LINEAR)
        svm.setC(1.0)
        svm.train(X[train], cv2.ml.ROW_SAMPLE, labels[train])
        pred = svm.predict(X[~train])[1].ravel().astype(int)
        acc = np.mean(pred == labels[~train])
        print('%-24s точність %.1f %%' % (title, 100 * acc))
        if best is None or acc > best[0]:
            best = (acc, title, pred)
    conf = np.zeros((4, 4), int)
    for t, p_ in zip(labels[~train], best[2]):
        conf[t, p_] += 1
    print('Матриця помилок (%s; рядок - справжній клас):' % best[1])
    print('%-10s' % '' + ''.join('%10s' % n for n in NAMES))
    for c in range(4):
        print('%-10s' % NAMES[c] + ''.join('%10d' % n for n in conf[c]))

    plt.figure(figsize=(10, 3.4))
    plt.subplot(1, 3, 1)
    plt.bar(NAMES, [np.sum(st[:, 1] == c) for c in range(4)], color=['tab:brown', 'tab:gray', 'gold', 'pink'])
    plt.title('Об\'єкти за класами', fontsize=10)
    plt.subplot(1, 3, 2)
    plt.hist(np.sqrt((st[:, 4] - st[:, 2]) * (st[:, 5] - st[:, 3])), bins=20)
    plt.xlabel('√(площа рамки), пікс.'); plt.title('Розмір об\'єктів', fontsize=10)
    plt.subplot(1, 3, 3)
    plt.hist(v, bins=20, color='tab:green')
    plt.xlabel('IoU'); plt.title('Проєкція габаритів vs маска', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS, 'dataset_stats.png'), dpi=150)


# ------------------------------- БЛОК ГОЛОВНИХ ВИКЛИКІВ -------------------------------------------------------
if __name__ == '__main__':
    os.makedirs(RESULTS, exist_ok=True)
    dataset_mode = '--dataset' in sys.argv
    if dataset_mode:
        Job.total = int(sys.argv[sys.argv.index('--dataset') + 1]) if len(sys.argv) > sys.argv.index('--dataset') + 1 \
            else 300
        for d in ('images', 'labels', 'masks'):
            os.makedirs(os.path.join(DATASET, d), exist_ok=True)
        with open(os.path.join(DATASET, 'classes.txt'), 'w') as f:
            f.write('\n'.join(CLASSES))
        seed(1)

    glutInit(sys.argv)
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_DEPTH | GLUT_RGB | GLUT_STENCIL)
    glutInitWindowSize(WIDTH, HEIGHT)
    glutCreateWindow(b'Toy conveyor line (LR9, variant 3)')
    glutSetOption(GLUT_ACTION_ON_WINDOW_CLOSE, GLUT_ACTION_CONTINUE_EXECUTION)
    Scene.quadric = gluNewQuadric()
    gluQuadricNormals(Scene.quadric, GLU_SMOOTH)
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.9, 0.9, 0.9, 1))
    glLightfv(GL_LIGHT0, GL_SPECULAR, (0.6, 0.6, 0.6, 1))
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_STENCIL_TEST)
    glEnable(GL_NORMALIZE)
    glShadeModel(GL_SMOOTH)
    glViewport(0, 0, WIDTH, HEIGHT)

    if dataset_mode:
        glutDisplayFunc(dataset_draw)
        glutMainLoop()
        report()
        print('Датасет збережено в', DATASET)
    else:
        warm_up(150)
        glutDisplayFunc(draw)
        glutKeyboardFunc(keyboard)
        glutSpecialFunc(special)
        glutMainLoop()
