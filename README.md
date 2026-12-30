# smart-swarm-robotic-system-

نظام روبوتات سربي ذكي للبحث والانقاذ التعاوني باستخدام ros2 والملاحة الذاتية والتنسيق بين عدة روبوتات

**Smart Swarm Robotic System for Earthquake Search and Rescue**: two simulated robots explore an unknown building together, share their maps over a simulated wireless link, and search for a missing person.

## الملفات الأساسية

| المجلد | الملف | المحتوى |
|---|---|---|
| **Seminar_2** | [Smart_Swarm_Project_Report.pdf](Seminar_2/Smart_Swarm_Project_Report.pdf) | **التقرير الجديد** |
| **Seminar_2** | [Smart_Swarm_Seminar_2.pdf](Seminar_2/Smart_Swarm_Seminar_2.pdf) | **العرض الجديد** |
| **Seminar_1** | [تقرير فصلي 1_.pdf](<Seminar_1/تقرير فصلي 1_.pdf>) | التقرير القديم |
| **Seminar_1** | [Smart Swarm Robotic System (4)_compressed.pdf](<Seminar_1/Smart Swarm Robotic System (4)_compressed.pdf>) | العرض القديم |
| [src](src) | | كود المشروع |
| [Research_Papers](Research_Papers) | | الأوراق البحثية |
| [our_project](our_project) | | ملفات التخطيط وتوصيف المشروع |

## حزم الكود

| الحزمة | وظيفتها |
|---|---|
| `swarm_sim` | عالم Gazebo والروبوتين |
| `swarm_mapping` | بناء الخريطة من حساس الليدار |
| `swarm_comm` | الوصلة اللاسلكية الافتراضية: المدى والضياع والتأخير |
| `swarm_exploration` | دمج الخرائط، توزيع المهام، تخطيط المسار بخوارزمية A*، واكتشاف الهدف |
| `rescue_description` | نموذج الروبوت الأول من بداية المشروع |

## التشغيل

المتطلبات: Ubuntu 24.04 و ROS 2 Jazzy و Gazebo Harmonic.

```bash
git clone https://github.com/leensro/smart-swarm-robotic-system-.git ~/rescue_robot_ws
cd ~/rescue_robot_ws
source /opt/ros/jazzy/setup.bash
colcon build
```

Terminal 1:

```bash
source ~/rescue_robot_ws/install/setup.bash
ros2 launch swarm_sim swarm.launch.py
```

Terminal 2:

```bash
source ~/rescue_robot_ws/install/setup.bash
ros2 launch swarm_exploration exploration.launch.py
```

## الفريق

**إعداد:** Leen Sroujieh, Lana Al Jouni

**إشراف:** Dr. Ibrahim Chouaib, Dr. Rawad Melhem, Eng. Marwa Alsafadi, Eng. Odie Abbas

Syrian Private University, Faculty of Artificial Intelligence Engineering
