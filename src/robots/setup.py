from setuptools import find_packages, setup
from glob import glob

package_name = 'robots'

# # Create a mapping of other files to be copied in the src -> install
# # build.  This is a list of tuples.  The first entry in the tuple is
# # the install folder into which to place things.  The second entry is
# # a list of files to place into that folder.
# otherfiles = [
#         ('share/' + package_name + '/meshes', glob('meshes/*')),
#         ('share/' + package_name + '/urdf',   glob('urdf/*')),
# ]


setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    # data_files=[
    #     ('share/ament_index/resource_index/packages',
    #         ['resource/' + package_name]),
    #     ('share/' + package_name, ['package.xml']),
    # ]+otherfiles,
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*')),
        ('share/' + package_name + '/rviz',   glob('rviz/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='joker',
    maintainer_email='robot@todo.todo',
    description='Team Joker EE 133a Project Fall 26-27',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
          'console_scripts': [
              'main = robots.main:main',
              'balls = robots.balls:main',
              'gui = robots.gui:main',
          ],
      },
)
