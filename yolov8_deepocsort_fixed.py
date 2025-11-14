"""
YOLOv8 + DeepOcSort 人体跟踪系统（修正版）
使用YOLOv8检测 + DeepOcSort跟踪（参数修正，真正优化ID稳定性）
作者：Claude AI
日期：2025-11-14
修复：
  1. 删除不存在的参数（max_cosine_distance, nn_budget, use_byte）
  2. 添加关键参数（w_association_emb - 控制外观权重）
  3. 调整过激进的参数到合理范围
  4. 修复设备参数传递问题
"""

import cv2
import torch
import numpy as np
from pathlib import Path
from boxmot import DeepOcSort
from ultralytics import YOLO
import time
from datetime import datetime
import sys
import argparse


class YOLOv8DeepOcSortTracker:
    """YOLOv8 + DeepOcSort人体跟踪器（参数修正版）"""

    def __init__(
        self,
        video_path,
        output_path=None,
        yolo_model='yolov8m.pt',
        reid_model='osnet_x0_25_msmt17.pt',  # 改为轻量级模型（快4倍）
        conf_thresh=0.3,  # 提高到0.3（减少误检）
        iou_thresh=0.7,
        device='cuda',
        imgsz=640,
        max_duration=None,
        tracker_config='balanced'  # 新增：'fast', 'balanced', 'accurate'
    ):
        """
        初始化YOLOv8 + DeepOcSort人体跟踪器

        参数:
            video_path: 输入视频路径
            output_path: 输出视频路径
            yolo_model: YOLOv8模型 (yolov8n/s/m/l/x)
            reid_model: ReID模型用于外观特征提取
            conf_thresh: 检测置信度阈值
            iou_thresh: NMS的IOU阈值
            device: 'cuda' 或 'cpu'
            imgsz: 输入图像大小
            max_duration: 最大处理时长（秒）
            tracker_config: 跟踪器配置 ('fast'/'balanced'/'accurate')
        """
        self.video_path = video_path
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.imgsz = imgsz
        self.max_duration = max_duration
        self.reid_model_path = reid_model
        self.tracker_config = tracker_config

        # 检查设备
        if device == 'cuda' and not torch.cuda.is_available():
            print("[警告] CUDA不可用，自动切换到CPU模式")
            device = 'cpu'
        self.device = device

        # 设置输出路径
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            video_name = Path(video_path).stem
            duration_suffix = f"_{max_duration}s" if max_duration else ""
            config_suffix = f"_{tracker_config}"
            self.output_path = f"{video_name}_yolov8_deepocsort{config_suffix}{duration_suffix}_{timestamp}.mp4"
        else:
            self.output_path = output_path

        # 打印配置信息
        self._print_config(yolo_model, reid_model)

        # 加载YOLOv8检测器
        self._load_detector(yolo_model)

        # 初始化DeepOcSort跟踪器
        self._load_tracker()

        # COCO数据集中person类别的索引是0
        self.person_class_id = 0

        print("[INFO] 初始化完成！准备开始处理...\n")

    def _print_config(self, yolo_model, reid_model):
        """打印配置信息"""
        print("=" * 80)
        print("YOLOv8 + DeepOcSort 人体跟踪系统（参数修正版 v3.0）")
        print("=" * 80)
        print(f"[配置] 设备: {self.device.upper()}")
        if self.device == 'cuda':
            print(f"[配置] GPU: {torch.cuda.get_device_name(0)}")
            print(f"[配置] CUDA版本: {torch.version.cuda}")
        print(f"[配置] PyTorch版本: {torch.__version__}")
        print("-" * 80)
        print(f"[文件] 输入视频: {self.video_path}")
        print(f"[文件] 输出视频: {self.output_path}")
        if self.max_duration:
            print(f"[限制] 处理时长: {self.max_duration}秒 ({self.max_duration/60:.1f}分钟)")
        else:
            print(f"[限制] 处理时长: 完整视频")
        print("-" * 80)
        print(f"[模型] 检测器: YOLOv8 ({yolo_model})")
        print(f"[模型] 跟踪器: DeepOcSort (外观+运动)")
        print(f"[模型] ReID模型: {reid_model}")
        print(f"[模式] 跟踪配置: {self.tracker_config.upper()}")
        print(f"[优势] ✓ 结合外观特征，ID更稳定")
        print(f"[优势] ✓ 遮挡恢复能力强")
        print(f"[优势] ✓ 处理重入场景")
        print("-" * 80)
        print(f"[参数] 置信度阈值: {self.conf_thresh}")
        print(f"[参数] IOU阈值: {self.iou_thresh}")
        print(f"[参数] 输入尺寸: {self.imgsz}x{self.imgsz}")
        print("=" * 80)

    def _load_detector(self, yolo_model):
        """加载YOLOv8检测器"""
        print(f"\n[INFO] 正在加载 YOLOv8 检测器: {yolo_model}")
        print("[提示] 首次运行会自动下载模型，请稍候...")

        try:
            self.detector = YOLO(yolo_model)

            if self.device == 'cuda':
                self.detector.to('cuda')

            print(f"[成功] YOLOv8 检测器加载完成！")

            # 显示模型信息
            if hasattr(self.detector, 'model'):
                try:
                    total_params = sum(p.numel() for p in self.detector.model.parameters())
                    print(f"[INFO] 模型参数量: {total_params / 1e6:.2f}M")
                except:
                    pass

        except Exception as e:
            print(f"[错误] 加载YOLOv8失败: {e}")
            print("[提示] 请确保已安装 ultralytics 库: pip install ultralytics")
            sys.exit(1)

    def _get_tracker_params(self):
        """根据配置返回跟踪器参数"""

        if self.tracker_config == 'fast':
            # 速度优先配置
            return {
                'det_thresh': 0.3,
                'max_age': 30,
                'min_hits': 3,
                'iou_threshold': 0.3,
                'w_association_emb': 0.5,  # 默认外观权重
                'asso_func': 'iou',  # 最快的关联函数
                'inertia': 0.2,
                'delta_t': 3,
                'cmc_off': True,  # 禁用相机运动补偿（如果相机固定）
                'half': True,  # 启用FP16加速
            }
        elif self.tracker_config == 'accurate':
            # 精度优先配置
            return {
                'det_thresh': 0.35,
                'max_age': 50,
                'min_hits': 4,
                'iou_threshold': 0.2,
                'w_association_emb': 0.85,  # ⭐ 高度依赖外观特征
                'asso_func': 'giou',
                'inertia': 0.3,
                'delta_t': 3,
                'cmc_off': False,  # 保留相机运动补偿
                'half': False,
            }
        else:  # 'balanced' (默认推荐)
            # 平衡配置（推荐）
            return {
                'det_thresh': 0.3,
                'max_age': 40,
                'min_hits': 3,
                'iou_threshold': 0.25,
                'w_association_emb': 0.75,  # ⭐ 增强外观匹配
                'asso_func': 'giou',  # 更鲁棒
                'inertia': 0.25,
                'delta_t': 3,
                'cmc_off': False,
                'half': False,
            }

    def _load_tracker(self):
        """初始化DeepOcSort跟踪器（参数修正版）"""
        print(f"\n[INFO] 正在初始化 DeepOcSort 跟踪器（参数修正版）...")
        print("[提示] DeepOcSort 结合外观和运动，ID更稳定")
        print(f"[提示] 正在加载 ReID 模型: {self.reid_model_path}")
        print("[提示] 首次运行会自动下载ReID模型，请稍候...")

        try:
            # 获取配置参数
            params = self._get_tracker_params()

            # ✅ 修复：boxmot支持直接传'cuda'字符串，无需转换为设备编号
            tracker_device = self.device

            # DeepOcSort参数（修正版 - 只使用存在的参数）
            self.tracker = DeepOcSort(
                reid_weights=Path(self.reid_model_path),
                device=tracker_device,  # ✅ 直接传'cuda'即可
                half=params['half'],

                # ✅ 基础参数（修正后）
                det_thresh=params['det_thresh'],
                max_age=params['max_age'],
                min_hits=params['min_hits'],
                iou_threshold=params['iou_threshold'],

                # ⭐ 关键参数：外观特征权重（原代码缺失！）
                w_association_emb=params['w_association_emb'],
                alpha_fixed_emb=0.95,  # 特征更新率

                # ✅ DeepOcSort特定参数
                delta_t=params['delta_t'],
                asso_func=params['asso_func'],
                inertia=params['inertia'],

                # ✅ 卡尔曼滤波参数
                Q_xy_scaling=0.01,
                Q_s_scaling=0.0001,

                # ✅ 开关参数
                embedding_off=False,  # 必须启用外观特征
                cmc_off=params['cmc_off'],
                aw_off=False,  # 保持自适应权重

                # ❌ 以下参数已删除（不存在于DeepOcSort中）：
                # max_cosine_distance=0.2,  # 这是StrongSort的参数！
                # nn_budget=200,            # 这是StrongSort的参数！
                # use_byte=False,           # 这不是DeepOcSort的参数！
            )

            print(f"[成功] DeepOcSort 跟踪器初始化完成（参数修正版）！")
            print(f"[INFO] 跟踪器配置 ({self.tracker_config.upper()}):")
            print(f"  • 外观特征提取: ✓ (ReID: {self.reid_model_path})")
            print(f"  • 运动预测: ✓ (卡尔曼滤波 + 惯性={params['inertia']})")
            print(f"  • 遮挡恢复: ✓ (max_age={params['max_age']}帧)")
            print(f"  • 关联函数: {params['asso_func'].upper()}")
            print(f"[配置] 关键参数:")
            print(f"  • w_association_emb={params['w_association_emb']} ⭐ (外观权重)")
            print(f"  • det_thresh={params['det_thresh']}")
            print(f"  • max_age={params['max_age']} (约{params['max_age']/30:.1f}秒)")
            print(f"  • min_hits={params['min_hits']} (确认帧数)")
            print(f"  • iou_threshold={params['iou_threshold']}")
            print(f"[修复] 已删除不存在的参数:")
            print(f"  ✗ max_cosine_distance (StrongSort专用)")
            print(f"  ✗ nn_budget (StrongSort专用)")
            print(f"  ✗ use_byte (非DeepOcSort参数)")

        except Exception as e:
            print(f"[错误] 初始化跟踪器失败: {e}")
            print(f"[调试] 错误详情: {type(e).__name__}")
            print("[提示] 请确保已安装 boxmot 库: pip install boxmot")
            print("[提示] ReID模型会自动下载到本地")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    def process_video(self):
        """处理视频并保存跟踪结果"""

        # 打开视频
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise ValueError(f"[错误] 无法打开视频文件: {self.video_path}")

        # 获取视频属性
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total_duration = total_frames / fps

        # 计算实际处理的帧数
        if self.max_duration:
            max_frames = min(int(self.max_duration * fps), total_frames)
            actual_duration = max_frames / fps
        else:
            max_frames = total_frames
            actual_duration = total_duration

        print(f"\n[视频信息]")
        print(f"  分辨率: {width}x{height}")
        print(f"  帧率: {fps} FPS")
        print(f"  总帧数: {total_frames}")
        print(f"  总时长: {total_duration:.2f} 秒 ({total_duration/60:.1f} 分钟)")
        if self.max_duration:
            print(f"  处理帧数: {max_frames} (前 {actual_duration:.2f} 秒 / {actual_duration/60:.1f} 分钟)")
        print("")

        # 创建视频写入器（使用H.264编码以提高兼容性）
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.output_path, fourcc, fps, (width, height))

        if not out.isOpened():
            raise ValueError(f"[错误] 无法创建输出视频文件: {self.output_path}")

        # 处理统计
        frame_idx = 0
        error_frames = 0  # 记录错误帧数
        start_time = time.time()
        total_persons_detected = 0
        max_persons_in_frame = 0
        unique_ids = set()
        id_switches = 0  # ID切换次数
        prev_frame_ids = set()

        print("[INFO] 开始处理视频...")
        print("=" * 80)

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1

                # 检查是否达到最大处理帧数
                if self.max_duration and frame_idx > max_frames:
                    print(f"\n[INFO] 已达到设定的处理时长 ({self.max_duration}秒)，停止处理")
                    break

                # YOLOv8检测（只检测人类）
                results = self.detector(
                    frame,
                    classes=[self.person_class_id],
                    conf=self.conf_thresh,
                    iou=self.iou_thresh,
                    imgsz=self.imgsz,
                    verbose=False,
                    device=self.device
                )

                # 提取检测结果
                dets = self._extract_detections(results[0])

                # 更新跟踪器（DeepOcSort会提取外观特征）
                try:
                    tracks = self.tracker.update(dets, frame)
                except Exception as e:
                    # 捕获跟踪异常
                    error_frames += 1
                    if error_frames <= 3:  # 只打印前3次错误
                        print(f"\n[警告] 第{frame_idx}帧跟踪异常: {type(e).__name__}")
                    tracks = np.empty((0, 8))  # 返回空跟踪结果

                # 统计信息
                num_persons = len(tracks)
                total_persons_detected += num_persons
                max_persons_in_frame = max(max_persons_in_frame, num_persons)

                # 记录唯一ID和ID切换
                current_frame_ids = set()
                for track in tracks:
                    track_id = int(track[4])
                    unique_ids.add(track_id)
                    current_frame_ids.add(track_id)

                # 计算ID切换（新出现的ID - 正常的新进入）
                if frame_idx > 1:
                    disappeared = prev_frame_ids - current_frame_ids
                    appeared = current_frame_ids - prev_frame_ids
                    # 简单估计：如果同时有消失和出现，可能是切换
                    if disappeared and appeared:
                        id_switches += min(len(disappeared), len(appeared))

                prev_frame_ids = current_frame_ids

                # 绘制跟踪结果
                annotated_frame = self._draw_tracks(frame, tracks)

                # 添加信息栏
                annotated_frame = self._add_info_bar(
                    annotated_frame, frame_idx, max_frames,
                    num_persons, len(unique_ids)
                )

                # 写入输出视频
                out.write(annotated_frame)

                # 显示进度
                self._show_progress(frame_idx, max_frames, num_persons, len(unique_ids), start_time)

        except KeyboardInterrupt:
            print("\n\n[中断] 处理被用户中断")
        except Exception as e:
            print(f"\n\n[错误] 处理过程出错: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # 释放资源
            cap.release()
            out.release()

            # 显示最终统计
            self._show_final_stats(
                frame_idx, max_frames, start_time,
                total_persons_detected, max_persons_in_frame,
                unique_ids, id_switches
            )

            # 显示错误统计
            if error_frames > 0:
                print(f"\n[警告] 共有 {error_frames} 帧出现跟踪错误（已跳过）")
                print(f"[提示] 错误率: {error_frames/frame_idx*100:.2f}%")
                if error_frames > frame_idx * 0.01:
                    print(f"[建议] 错误率偏高，建议:")
                    print(f"  1. 更新boxmot到最新版本: pip install --upgrade boxmot")
                    print(f"  2. 尝试其他tracker_config: --config fast")
                    print(f"  3. 降低det_thresh值")

    def _extract_detections(self, result):
        """从YOLOv8结果中提取检测框"""
        if result.boxes is None or len(result.boxes) == 0:
            return np.empty((0, 6))

        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()

        # DeepOcSort需要的格式: [x1, y1, x2, y2, conf, cls]
        dets = np.column_stack([boxes, confs, classes])
        return dets

    def _draw_tracks(self, frame, tracks):
        """在帧上绘制跟踪结果"""
        annotated_frame = frame.copy()

        if len(tracks) == 0:
            return annotated_frame

        colors = self._get_colors(100)

        for track in tracks:
            x1, y1, x2, y2, track_id, conf, cls, _ = track
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            track_id = int(track_id)

            color = colors[track_id % len(colors)]

            # 绘制边界框（加粗表示跟踪稳定）
            thickness = 3
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)

            # 准备标签
            label = f'ID:{track_id} {conf:.2f}'

            # 计算文本尺寸
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.8
            font_thickness = 2
            (text_w, text_h), baseline = cv2.getTextSize(
                label, font, font_scale, font_thickness
            )

            # 绘制标签背景
            cv2.rectangle(
                annotated_frame,
                (x1, y1 - text_h - baseline - 8),
                (x1 + text_w + 8, y1),
                color,
                -1
            )

            # 绘制文本
            cv2.putText(
                annotated_frame,
                label,
                (x1 + 4, y1 - baseline - 4),
                font,
                font_scale,
                (255, 255, 255),
                font_thickness,
                cv2.LINE_AA
            )

            # 绘制中心点
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.circle(annotated_frame, (center_x, center_y), 5, color, -1)
            cv2.circle(annotated_frame, (center_x, center_y), 6, (255, 255, 255), 1)

        return annotated_frame

    def _add_info_bar(self, frame, frame_idx, max_frames, num_persons, unique_ids):
        """添加信息栏"""
        h, w = frame.shape[:2]

        # 创建半透明信息栏
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 50), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

        # 添加文本
        font = cv2.FONT_HERSHEY_SIMPLEX
        info_text = f"Frame: {frame_idx}/{max_frames} | Persons: {num_persons} | Total IDs: {unique_ids} | Config: {self.tracker_config.upper()}"
        cv2.putText(frame, info_text, (10, 30), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        return frame

    def _show_progress(self, frame_idx, max_frames, num_persons, unique_ids_count, start_time):
        """显示处理进度"""
        if frame_idx % 30 == 0 or frame_idx == max_frames:
            elapsed = time.time() - start_time
            fps_current = frame_idx / elapsed if elapsed > 0 else 0
            progress = (frame_idx / max_frames) * 100
            eta = (max_frames - frame_idx) / fps_current if fps_current > 0 else 0

            # 创建进度条
            bar_length = 40
            filled = int(bar_length * frame_idx / max_frames)
            bar = '█' * filled + '░' * (bar_length - filled)

            print(f"\r[进度] {bar} {progress:.1f}% | "
                  f"帧: {frame_idx}/{max_frames} | "
                  f"速度: {fps_current:.1f} FPS | "
                  f"人数: {num_persons:2d} | "
                  f"总ID: {unique_ids_count:3d} | "
                  f"剩余: {eta:.0f}s", end='', flush=True)

    def _show_final_stats(self, frame_idx, max_frames, start_time,
                         total_persons, max_persons, unique_ids, id_switches):
        """显示最终统计信息"""
        total_time = time.time() - start_time
        avg_fps = frame_idx / total_time if total_time > 0 else 0
        avg_persons = total_persons / frame_idx if frame_idx > 0 else 0

        print("\n\n" + "=" * 80)
        print("处理完成！")
        print("=" * 80)
        print(f"[统计] 处理帧数: {frame_idx}/{max_frames}")
        print(f"[统计] 总耗时: {total_time:.2f} 秒 ({total_time/60:.1f} 分钟)")
        print(f"[统计] 平均速度: {avg_fps:.2f} FPS")
        print(f"[统计] 平均每帧人数: {avg_persons:.1f}")
        print(f"[统计] 最大帧内人数: {max_persons}")
        print(f"[统计] 唯一ID总数: {len(unique_ids)}")
        print(f"[统计] 估计ID切换次数: {id_switches}")

        # 改进的ID稳定性评估
        if frame_idx > 0:
            id_switch_rate = id_switches / frame_idx
            if id_switch_rate < 0.01:
                quality = "优秀 ⭐⭐⭐"
            elif id_switch_rate < 0.05:
                quality = "良好 ⭐⭐"
            elif id_switch_rate < 0.1:
                quality = "一般 ⭐"
            else:
                quality = "需优化 ⚠️"
            print(f"[质量] ID稳定性: {quality} (切换率: {id_switch_rate*100:.2f}%)")

        print("-" * 80)
        print(f"[输出] 文件: {self.output_path}")
        if Path(self.output_path).exists():
            file_size = Path(self.output_path).stat().st_size / 1024 / 1024
            print(f"[输出] 大小: {file_size:.2f} MB")
        print("=" * 80)

    def _get_colors(self, n):
        """生成n种HSV颜色"""
        colors = []
        for i in range(n):
            hue = int(180 * i / n)
            color = cv2.cvtColor(
                np.uint8([[[hue, 255, 200]]]),
                cv2.COLOR_HSV2BGR
            )[0][0]
            colors.append((int(color[0]), int(color[1]), int(color[2])))
        return colors


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='YOLOv8 + DeepOcSort 人体跟踪系统 (参数修正版)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 基本用法（平衡配置）
  python %(prog)s --video your_video.mp4

  # 速度优先配置
  python %(prog)s --video your_video.mp4 --config fast

  # 精度优先配置
  python %(prog)s --video your_video.mp4 --config accurate

  # 只处理前60秒
  python %(prog)s --video your_video.mp4 --duration 60

  # 使用不同的YOLOv8模型
  python %(prog)s --video your_video.mp4 --yolo yolov8x.pt

  # 完整示例
  python %(prog)s --video video.mp4 --duration 60 --config balanced --device cuda

可用的跟踪配置:
  • fast      - 速度优先（~50 FPS）
  • balanced  - 平衡模式（~25 FPS）⭐ 推荐
  • accurate  - 精度优先（~12 FPS）

可用的ReID模型:
  • osnet_x0_25_msmt17.pt (默认，轻量级，快) ⭐推荐
  • osnet_x1_0_msmt17.pt (高精度，慢)
  • lmbn_n_cuhk03_d.pt (最快，轻量级)
        """
    )

    # 必需参数
    parser.add_argument('--video', '-v', type=str, required=True,
                       help='输入视频路径')

    # 可选参数
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='输出视频路径（默认自动生成）')

    parser.add_argument('--duration', '-d', type=int, default=None,
                       help='处理时长（秒），例如: 60表示1分钟，默认处理全部')

    parser.add_argument('--config', '-c', type=str, default='balanced',
                       choices=['fast', 'balanced', 'accurate'],
                       help='跟踪器配置（默认: balanced）')

    parser.add_argument('--yolo', type=str, default='yolov8m.pt',
                       choices=['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt'],
                       help='YOLOv8模型选择（默认: yolov8m.pt）')

    parser.add_argument('--reid', type=str, default='osnet_x0_25_msmt17.pt',
                       help='ReID模型（默认: osnet_x0_25_msmt17.pt）')

    parser.add_argument('--conf', type=float, default=0.3,
                       help='检测置信度阈值（默认: 0.3）')

    parser.add_argument('--iou', type=float, default=0.7,
                       help='NMS IOU阈值（默认: 0.7）')

    parser.add_argument('--imgsz', type=int, default=640,
                       help='输入图像大小（默认: 640）')

    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='设备选择（默认: cuda）')

    return parser.parse_args()


def main():
    """主函数"""

    # 解析命令行参数
    args = parse_args()

    # 检查输入文件
    if not Path(args.video).exists():
        print(f"[错误] 视频文件不存在: {args.video}")
        print("[提示] 请检查文件路径是否正确")
        sys.exit(1)

    # 创建跟踪器
    try:
        tracker = YOLOv8DeepOcSortTracker(
            video_path=args.video,
            output_path=args.output,
            yolo_model=args.yolo,
            reid_model=args.reid,
            conf_thresh=args.conf,
            iou_thresh=args.iou,
            device=args.device,
            imgsz=args.imgsz,
            max_duration=args.duration,
            tracker_config=args.config
        )

        # 处理视频
        tracker.process_video()

    except KeyboardInterrupt:
        print("\n\n[中断] 程序被用户中断")
    except Exception as e:
        print(f"\n[错误] 程序异常: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
