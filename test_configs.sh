#!/bin/bash

# ==============================================================================
# YOLOv8 + DeepOcSort 配置对比测试脚本
# 用途：对比三种配置模式的性能和效果
# 作者：Claude AI
# 日期：2025-11-14
# ==============================================================================

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 检查参数
if [ $# -lt 1 ]; then
    echo -e "${RED}错误：缺少视频文件参数${NC}"
    echo ""
    echo "用法："
    echo "  $0 <视频文件> [处理时长（秒）]"
    echo ""
    echo "示例："
    echo "  $0 input.mp4 60        # 处理60秒"
    echo "  $0 input.mp4           # 处理整个视频"
    exit 1
fi

VIDEO_FILE=$1
DURATION=${2:-60}  # 默认60秒
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RESULTS_DIR="test_results_${TIMESTAMP}"

# 检查视频文件是否存在
if [ ! -f "$VIDEO_FILE" ]; then
    echo -e "${RED}错误：视频文件不存在: $VIDEO_FILE${NC}"
    exit 1
fi

# 检查Python脚本是否存在
if [ ! -f "yolov8_deepocsort_fixed.py" ]; then
    echo -e "${RED}错误：找不到 yolov8_deepocsort_fixed.py${NC}"
    echo "请确保脚本在当前目录下"
    exit 1
fi

# 创建结果目录
mkdir -p "$RESULTS_DIR"

echo -e "${BLUE}======================================================================${NC}"
echo -e "${BLUE}YOLOv8 + DeepOcSort 配置对比测试${NC}"
echo -e "${BLUE}======================================================================${NC}"
echo -e "视频文件: ${GREEN}$VIDEO_FILE${NC}"
echo -e "处理时长: ${GREEN}${DURATION}秒${NC}"
echo -e "结果目录: ${GREEN}$RESULTS_DIR${NC}"
echo -e "${BLUE}======================================================================${NC}"
echo ""

# 配置列表
configs=("fast" "balanced" "accurate")
config_names=("速度优先" "平衡模式" "精度优先")

# 存储结果
declare -A results

# 运行测试
for i in "${!configs[@]}"; do
    config="${configs[$i]}"
    config_name="${config_names[$i]}"

    echo -e "${YELLOW}----------------------------------------------------------------------${NC}"
    echo -e "${YELLOW}[${i+1}/3] 测试配置: ${config_name} (${config})${NC}"
    echo -e "${YELLOW}----------------------------------------------------------------------${NC}"

    # 输出文件名
    output_file="${RESULTS_DIR}/output_${config}.mp4"
    log_file="${RESULTS_DIR}/log_${config}.txt"

    # 记录开始时间
    start_time=$(date +%s)

    # 运行跟踪
    echo -e "${GREEN}开始处理...${NC}"
    python yolov8_deepocsort_fixed.py \
        --video "$VIDEO_FILE" \
        --duration $DURATION \
        --config "$config" \
        --output "$output_file" \
        --device cuda 2>&1 | tee "$log_file"

    exit_code=${PIPESTATUS[0]}

    # 记录结束时间
    end_time=$(date +%s)
    elapsed=$((end_time - start_time))

    # 检查是否成功
    if [ $exit_code -eq 0 ] && [ -f "$output_file" ]; then
        echo -e "${GREEN}✓ 处理成功！${NC}"

        # 提取统计信息
        fps=$(grep "平均速度:" "$log_file" | grep -oP '\d+\.\d+(?= FPS)')
        total_ids=$(grep "唯一ID总数:" "$log_file" | grep -oP '\d+')
        id_switches=$(grep "估计ID切换次数:" "$log_file" | grep -oP '\d+')
        file_size=$(du -h "$output_file" | cut -f1)

        # 存储结果
        results["${config}_time"]=$elapsed
        results["${config}_fps"]=$fps
        results["${config}_ids"]=$total_ids
        results["${config}_switches"]=$id_switches
        results["${config}_size"]=$file_size

        echo -e "  耗时: ${GREEN}${elapsed}秒${NC}"
        echo -e "  速度: ${GREEN}${fps} FPS${NC}"
        echo -e "  输出: ${GREEN}${output_file}${NC} (${file_size})"
    else
        echo -e "${RED}✗ 处理失败！${NC}"
        results["${config}_status"]="失败"
    fi

    echo ""
    sleep 2  # 等待2秒再开始下一个测试
done

# 生成对比报告
echo -e "${BLUE}======================================================================${NC}"
echo -e "${BLUE}测试完成！生成对比报告...${NC}"
echo -e "${BLUE}======================================================================${NC}"
echo ""

report_file="${RESULTS_DIR}/comparison_report.txt"

{
    echo "======================================================================"
    echo "YOLOv8 + DeepOcSort 配置对比报告"
    echo "======================================================================"
    echo "测试时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "视频文件: $VIDEO_FILE"
    echo "处理时长: ${DURATION}秒"
    echo "======================================================================"
    echo ""
    echo "配置对比："
    echo "----------------------------------------------------------------------"
    printf "%-15s %-12s %-10s %-10s %-12s %-10s\n" \
        "配置" "耗时(秒)" "速度(FPS)" "总ID数" "ID切换" "文件大小"
    echo "----------------------------------------------------------------------"

    for i in "${!configs[@]}"; do
        config="${configs[$i]}"
        config_name="${config_names[$i]}"

        if [ -z "${results[${config}_status]}" ]; then
            printf "%-15s %-12s %-10s %-10s %-12s %-10s\n" \
                "$config_name" \
                "${results[${config}_time]}" \
                "${results[${config}_fps]}" \
                "${results[${config}_ids]}" \
                "${results[${config}_switches]}" \
                "${results[${config}_size]}"
        else
            printf "%-15s %-12s\n" "$config_name" "失败"
        fi
    done

    echo "----------------------------------------------------------------------"
    echo ""
    echo "文件列表："
    echo "----------------------------------------------------------------------"
    ls -lh "${RESULTS_DIR}/"*.mp4 2>/dev/null
    echo "======================================================================"
    echo ""
    echo "详细日志："
    for config in "${configs[@]}"; do
        echo "  - ${RESULTS_DIR}/log_${config}.txt"
    done
    echo "======================================================================"

} | tee "$report_file"

echo ""
echo -e "${GREEN}对比报告已保存到: ${report_file}${NC}"
echo ""

# 推荐配置
echo -e "${YELLOW}======================================================================${NC}"
echo -e "${YELLOW}推荐配置（根据测试结果）：${NC}"
echo -e "${YELLOW}======================================================================${NC}"

# 简单的推荐逻辑
if [ ! -z "${results[balanced_fps]}" ]; then
    balanced_fps=${results[balanced_fps]}
    balanced_switches=${results[balanced_switches]}

    if (( $(echo "$balanced_fps > 20" | bc -l) )); then
        echo -e "${GREEN}✓ 推荐使用 'balanced' 配置${NC}"
        echo "  理由：速度快 (${balanced_fps} FPS)，ID稳定性好"
    else
        echo -e "${GREEN}✓ 如果需要更快速度，建议使用 'fast' 配置${NC}"
    fi
fi

echo -e "${YELLOW}======================================================================${NC}"
echo ""
echo -e "${BLUE}测试完成！${NC}"
echo -e "结果目录: ${GREEN}$RESULTS_DIR${NC}"
echo ""
