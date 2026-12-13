# 13. SQL 기반 상품·판매·배송 데이터베이스 구축

> 라이프스타일 상품 판매 서비스의 사용자·판매자·상품·브랜드·리뷰·배송 데이터를 **13개 테이블 관계형 DB**로 통합하고,
> Python–MySQL로 적재부터 리뷰 검색·평점 통계 조회까지 구현함.

| 항목 | 내용 |
|---|---|
| 구분 | 데이터베이스 수업 팀 프로젝트 |
| 기간 | 2026.05 ~ 2026.06 |
| 팀 | 5인 |
| 내 역할 | 초기 ERD 직접 작성 → 최종 ERD·스키마 도식(draw.io), 일정 관리, **요구사항 대조 검토** |
| 사용 기술 | MySQL, Python(pymysql), ERD, SQL View·집계 쿼리, CSV ETL |

---

## 1. 데이터 모델 설계
![처음 손으로 그린 초기 ERD](db_initial_erd.jpg)

![설계](db_p2.jpg)
- 핵심 엔티티: USER, SELLER, PRODUCT, BRAND, CATEGORY, REVIEW, DELIVERY_METHOD 등.
- **M:N 관계 분리:** 브랜드–판매자, 상품–배송방식, 사용자–상품(팔로우·스크랩)을 관계 테이블로 분리.
- PRODUCT_DELIVERY에 무료배송·해외구매·당일출고 여부를 **관계 속성**으로 반영.
- 리뷰 평점을 통합·가격·배송·디자인·내구성으로 분리해 세부 분석 가능하게 설계.
- 동일 상품을 여러 판매자가 취급할 경우 생기는 **PK 구조 문제를 미리 식별**해 문서화.

## 2. 적재와 조회
![구현](db_p3.jpg)

| 단계 | 내용 |
|---|---|
| R3-1 | Schema 생성 |
| R3-2 | 13개 Table 생성 (PK·FK·Check 제약) |
| R3-3 | CSV 원본은 수정하지 않고 Python에서 결측·자료형 처리 후 적재 (회원 152,434건 등) |
| R3-4 | 16개 외래키 참조 제약 적용 |
| R3-5 | View·Query 제공 |

- 상품명 검색 → 상품 선택 → View 생성 → 평균 평점·점수대별 분포·상세 리뷰 출력.
- 사용 SQL: `LIKE`, `VIEW`, `AVG`, `COUNT`, `GROUP BY`, `CASE`, `ORDER BY`.

```sql
-- 점수대별 리뷰 분포 (발췌)
SELECT CASE
         WHEN overall_rating BETWEEN 0 AND 0.75 THEN '0점대'
         WHEN overall_rating BETWEEN 1 AND 1.75 THEN '1점대'
         -- ...
       END AS rating_group, COUNT(*)
FROM rating_review
GROUP BY rating_group;
```

### 구현 단계별 기록 (Part III 팀 구현 산출물, R3-1 ~ R3-4)
![Part III 범위와 흐름](dbr_p1.jpg)

| R3-1. Schema 생성 | R3-2. Table 생성 |
|---|---|
| ![R3-1](dbr_p2.jpg) | ![R3-2](dbr_p3.jpg) |

| R3-3. CSV 데이터 적재 | R3-4. Foreign Key 추가 |
|---|---|
| ![R3-3](dbr_p4.jpg) | ![R3-4](dbr_p5.jpg) |

## 3. 직무 연결
- 상품·거래처·배송 방식처럼 **서로 다른 운영 데이터를 키 기준으로 연결하고 정합성을 관리**하는 경험 → 생산·SCM의 기준정보(품목·BOM·거래처) 관리와 같은 구조.
- SQLD 학습과 연결된 실습.

## 4. 원본 ERD · 스키마
![ERD](TEAM1_ERD.png)
![DB 스키마](TEAM1_DB_schema.png)

> 코드: [`code/DB_team01.py`](code/DB_team01.py) — 스키마 생성, CSV 적재(ETL), 요구 쿼리·뷰. DB 접속 정보는 환경변수(`DB_HOST`, `DB_USER`, `DB_PASSWORD`)로 입력.

[← 전체 포트폴리오](../../README.md)
