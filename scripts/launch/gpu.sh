# GPU 잠금. 다른 스크립트에서: . /Users/ohhalim/git_box/two_hand/gpu.sh; gpu_lock <이름>    (끝나거나 종료되면 자동 해제, 먼저 풀려면 gpu_unlock)
# owner에 프로세스 번호를 적고, 주인 프로세스가 사라진 잠금만 정리. 배터리 보호로 멈춘 프로세스는 살아 있는 것으로 봄
GPU_LOCK=${GPU_LOCK:-/Users/ohhalim/git_box/.gpu_lock}
gpu_pid() { sed -n 's/^pid \([0-9][0-9]*\) .*/\1/p' "$1/owner" 2>/dev/null; }
gpu_lock() {
  until mkdir "$GPU_LOCK" 2>/dev/null; do
    local p=$(gpu_pid "$GPU_LOCK") s=$GPU_LOCK.stale.$$
    if [ -n "$p" ] && ! kill -0 $p 2>/dev/null && mv "$GPU_LOCK" "$s" 2>/dev/null; then
      if [ "$(gpu_pid "$s")" = "$p" ]; then echo "주인 없는 잠금 정리: $(cat "$s/owner")"; rm -f "$s/owner"; rmdir "$s"
      else mv "$s" "$GPU_LOCK"; fi                      # 그사이 다른 작업이 새로 잡은 잠금: 되돌림
      continue
    fi
    sleep ${GPU_WAIT:-5}
  done
  echo "pid $$ $1 $(date '+%m-%d %H:%M:%S')" > "$GPU_LOCK/owner"; trap gpu_unlock EXIT
  trap 'kill $(jobs -p) 2>/dev/null; wait; exit 143' TERM INT HUP       # 뒤에서 돌던 내 자식까지 끝난 뒤 잠금 해제
}
gpu_unlock() { [ "$(gpu_pid "$GPU_LOCK")" = $$ ] && rm -f "$GPU_LOCK/owner" && rmdir "$GPU_LOCK"; return 0; }
