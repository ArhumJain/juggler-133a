'''gui.py

   A window with a slider for each juggling setting and a button that
   shoots a ball at the robot. Run it while main is running:

      ros2 run robots gui

   Node:        /gui
   Publish:     /shoot                          std_msgs/Empty

'''

import sys
import rclpy

from PyQt5.QtCore       import Qt, QTimer
from PyQt5.QtWidgets    import QApplication, QWidget, QGridLayout
from PyQt5.QtWidgets    import QLabel, QSlider, QCheckBox, QPushButton
from rclpy.node         import Node
from rclpy.parameter    import Parameter
from rcl_interfaces.srv import SetParameters
from std_msgs.msg       import Empty


# (setting, lowest, highest, value it starts at)
SLIDERS = [('flight_min',    0.4, 2.0, 1.2),
           ('flight_max',    0.4, 2.0, 1.2),
           ('side_spread',   0.0, 0.2, 0.0),
           ('hold_time',     0.1, 1.0, 0.3),
           ('vel_noise',     0.0, 0.5, 0.0),
           ('drag',          0.0, 1.0, 0.0),
           ('wind_x',       -3.0, 3.0, 0.0),
           ('wind_y',       -3.0, 3.0, 0.0),
           ('gust_strength', 0.0, 3.0, 0.0)]

STEPS = 200     # positions on each slider


class GUI(QWidget):
    def __init__(self, node):
        super().__init__()
        self.setWindowTitle('Juggler')

        self.pub = node.create_publisher(Empty, '/shoot', 1)
        self.client = node.create_client(SetParameters, '/trajectory/set_parameters')

        layout = QGridLayout(self)
        for (row, (name, lo, hi, start)) in enumerate(SLIDERS):
            slider = QSlider(Qt.Horizontal)
            slider.setMinimumWidth(250)
            slider.setRange(0, STEPS)
            slider.setValue(round(STEPS * (start - lo) / (hi - lo)))
            number = QLabel('%.2f' % start)

            def moved(k, name=name, lo=lo, hi=hi, number=number):
                value = lo + (hi - lo) * k / STEPS
                number.setText('%.2f' % value)
                self.set(name, value)
            slider.valueChanged.connect(moved)

            layout.addWidget(QLabel(name), row, 0)
            layout.addWidget(slider, row, 1)
            layout.addWidget(number, row, 2)

        respawn = QCheckBox('dropped balls come back')
        respawn.setChecked(True)
        respawn.toggled.connect(lambda on: self.set('respawn', on))
        layout.addWidget(respawn, len(SLIDERS), 0, 1, 3)

        button = QPushButton('Shoot a ball')
        button.clicked.connect(lambda: self.pub.publish(Empty()))
        layout.addWidget(button, len(SLIDERS) + 1, 0, 1, 3)

    def set(self, name, value):
        param = Parameter(name, value=value).to_parameter_msg()
        self.client.call_async(SetParameters.Request(parameters=[param]))


def main(args=None):
    rclpy.init(args=args)
    node = Node('gui')

    app = QApplication(sys.argv)
    gui = GUI(node)
    gui.show()

    # Qt runs the window, so let ROS do its work every 10ms in between
    timer = QTimer()
    timer.timeout.connect(lambda: rclpy.spin_once(node, timeout_sec=0))
    timer.start(10)
    app.exec_()

    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
