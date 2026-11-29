# 과제①·② 원본 데이터

과제① 원본은 `US101_0750_0805_scene(sample).pickle`이며 `(10000, 7, 71, 14)` 배열이다. 고유 Ego 1,616대가 여러 시나리오에 반복된다. 입력은 차량 7대의 x·y 좌표다.

과제②는 5조 US-101 `trajectories-0805am-0820am.txt`, I-80 `trajectories-0500-0515.txt`와 공통 `RoundaboutA-01.csv`를 사용했다. 과제① 원본과 입력·평가 정의가 다르다.

원본과 대용량 실행 결과는 [자료 다운로드 안내](../docs/archive_downloads.md)를 따른다. `archive_manifest.json`은 크기와 SHA-256, `pbl2_results_archive_index.json`은 전체 결과 ZIP 내부 목록이다. GitHub의 일반 코드 폴더에는 원본 대용량 바이너리를 중복 저장하지 않는다.
