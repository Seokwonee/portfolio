import os
import mysql.connector
import csv

# TODO: REPLACE THE VALUE OF VARIABLE team (EX. TEAM 1 --> team = 1)
team = 1

# Requirement1: create schema ( name: ISA_team## )
def requirement1(host, user, password):
    cnx = mysql.connector.connect(host=host, user=user, password=password)
    cursor = cnx.cursor()
    cursor.execute('SET GLOBAL innodb_buffer_pool_size=2*1024*1024*1024;')
    print('Creating schema...')

    # TODO: WRITE CODE HERE
    cursor.execute(f'DROP DATABASE IF EXISTS DB_team{team :02d};')
    cursor.execute(f'CREATE DATABASE IF NOT EXISTS DB_team{team :02d};')
    # TODO: WRITE CODE HERE
    cursor.close()

# Requierement2: create table
def requirement2(host, user, password):
    cnx = mysql.connector.connect(host=host, user=user, password=password)
    cursor = cnx.cursor()
    cursor.execute('SET GLOBAL innodb_buffer_pool_size=2*1024*1024*1024;')
    print('Creating tables...')

    # TODO: WRITE CODE HERE
    cursor.execute(f'USE DB_team{team :02d};')
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS USER(
    id VARCHAR(255) NOT NULL,
    nickname VARCHAR(255),
    PRIMARY KEY (id)   );
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS FOLLOW(
    follower_id VARCHAR(255) NOT NULL,
    followee_id VARCHAR(255) NOT NULL,
    PRIMARY KEY (follower_id, followee_id)  );
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS SELLER(
    id VARCHAR(255) NOT NULL,
    name VARCHAR(255),
    address VARCHAR(255),
    PRIMARY KEY (id) );
   ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS BRAND(
    id VARCHAR(255) NOT NULL,
    name VARCHAR(255),
    PRIMARY KEY (id)  );
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS CS_TEAM(
    seller_id VARCHAR(255) NOT NULL,
    cs_phone VARCHAR(255) NOT NULL,
    email VARCHAR(255) NOT NULL,
    PRIMARY KEY (seller_id, cs_phone, email) );
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS BRAND_SELLER(
    brand_id VARCHAR(255) NOT NULL,
    seller_id VARCHAR(255) NOT NULL,
    PRIMARY KEY (brand_id, seller_id)    );
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS SELLER_USER(
    user_id VARCHAR(255) NOT NULL,
    seller_id VARCHAR(255) NOT NULL,
    PRIMARY KEY (user_id, seller_id));
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS CATEGORY(
    id VARCHAR(255) NOT NULL,
    name VARCHAR(255),
    PRIMARY KEY (id)   );
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS PRODUCT(
    id VARCHAR(255) NOT NULL,
    name VARCHAR(255),
    selling_price INT(11),
    original_price INT(11),
    refund_fee INT(11),
    exchange_fee INT(11),
    brand_id VARCHAR(255),
    category_id VARCHAR(255),
    seller_id VARCHAR(255),
    PRIMARY KEY (id)    );
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS SCRAP(
    user_id VARCHAR(255) NOT NULL,
    product_id VARCHAR(255) NOT NULL,
    PRIMARY KEY (user_id, product_id)  );
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS REVIEW(
    id VARCHAR(255) NOT NULL,
    product_id VARCHAR(255),
    user_id VARCHAR(255),
    created_at DATE,
    comment VARCHAR(200),
    overall_rating DECIMAL(3, 2) NOT NULL,
    cost_rating DECIMAL(3, 2) DEFAULT 0,
    delivery_rating DECIMAL(3, 2) DEFAULT 0,
    design_rating DECIMAL(3, 2) DEFAULT 0,
    durability_rating DECIMAL(3, 2) DEFAULT 0,
    PRIMARY KEY (id) );
    ''')

    for rating in ["overall_rating", "cost_rating", "delivery_rating",
                   "design_rating", "durability_rating"]:
        cursor.execute(f'''
        ALTER TABLE REVIEW
        ADD CONSTRAINT CHECK (({rating} BETWEEN 0 AND 5) AND {rating} % 0.25 = 0);
        ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS DELIVERY_METHOD(
    id VARCHAR(255) NOT NULL,
    name VARCHAR(255),
    PRIMARY KEY (id)    );
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS PRODUCT_DELIVERY(
    product_id VARCHAR(255) NOT NULL,
    delivery_method_id VARCHAR(255) NOT NULL,
    is_free_delivery TINYINT(1),
    is_overseas_purchase TINYINT(1),
    is_departure_today TINYINT(1),
    PRIMARY KEY (product_id, delivery_method_id)    );
    ''')
    # TODO: WRITE CODE HERE
    cursor.close()


# Requirement3: insert data
def requirement3(host, user, password, directory):
    cnx = mysql.connector.connect(host=host, user=user, password=password)
    cursor = cnx.cursor()
    cursor.execute('SET GLOBAL innodb_buffer_pool_size=2*1024*1024*1024;')
    print('Inserting data...')

    # TODO: WRITE CODE HERE
    cursor.execute(f'USE DB_team{team :02d};')
    for file_name in ["user","follow","brand","seller","cs_team","brand_seller","seller_user",
                      "category","product","scrap","review","delivery_method","product_delivery"]:
        with open(f"{directory}{file_name}.csv", 'r', encoding='utf-8') as csv_data:
            for row in csv_data.readlines()[1:]:
                row = row.strip().split(',')
                try:
                    for idx in range(len(row)):
                        if row[idx] == '':
                            if file_name == 'review' and idx in [6,7,8,9]: row[idx] = 0
                            else: row[idx] ='null'
                            continue
                        if file_name == 'product' and idx in [2,3,4,5]:
                            row[idx] = int(row[idx])
                        if file_name == 'review' and idx in [5,6,7,8,9]:
                            row[idx] = float(row[idx])

                    row = tuple(row)
                    sql = f'INSERT INTO {file_name} VALUES {row};'
                    sql = sql.replace('\'null\'', 'null')
                    cursor.execute(sql)
                except:
                    continue
    cnx.commit()
    # TODO: WRITE CODE HERE
    cursor.close()

# Requirement4: add constraint (foreign key)
def requirement4(host, user, password):
    cnx = mysql.connector.connect(host=host, user=user, password=password)
    cursor = cnx.cursor()
    cursor.execute('SET GLOBAL innodb_buffer_pool_size=2*1024*1024*1024;')
    print('Adding constraints...')

    # TODO: WRITE CODE HERE
    cursor.execute(f'USE DB_team{team :02d};')
    references = {"follow" : [("follower_id", "user", "id"), ("followee_id", "user", "id")],
                  "cs_team" : [("seller_id", "seller", "id")],
                  "brand_seller" : [("brand_id", "brand","id"), ("seller_id", "seller", "id")],
                  "seller_user" : [("seller_id", "seller", "id"), ("user_id", "user", "id")],
                  "product" : [("brand_id", "brand","id"), ("category_id", "category", "id"), ("seller_id", "seller", "id")],
                  "scrap" : [("user_id", "user", "id"), ("product_id", "product", "id")],
                  "review" : [("product_id", "product", "id"), ("user_id", "user", "id")],
                  "product_delivery" : [("product_id", "product", "id"), ("delivery_method_id", "delivery_method", "id")]}
    for table_name in references.keys():
        for foreign_key in references[table_name]:
            cursor.execute(f'ALTER TABLE {table_name} ADD CONSTRAINT FOREIGN KEY ({foreign_key[0]}) REFERENCES {foreign_key[1]}({foreign_key[2]});')
    # TODO: WRITE CODE HERE
    cursor.close()

# Requirement5: create views
def requirement5(host, user, password):
    cnx = mysql.connector.connect(host=host, user=user, password=password)
    cursor = cnx.cursor()
    cursor.execute('SET GLOBAL innodb_buffer_pool_size=2*1024*1024*1024;')
    print('Creating views...')

    # TODO: WRITE CODE HERE
    cursor.execute(f'USE DB_team{team :02d};')
    while 1:
        search = input('Finding?(0000 -> Exit) : ')
        print()
        if search == '0000': break
        new_searching = {}

        cursor.execute(f'SELECT name FROM PRODUCT WHERE name LIKE "%{search}%";')
        product_list = [row[0] for row in cursor]
        for product in product_list:
            if search in product: new_searching[len(new_searching)] = product
        if len(new_searching) == 0:
            continue
        elif len(new_searching) == 1:
            searching_name = f"'{list(new_searching.values())[0]}'"
        else:
            search_idx = input(f'{new_searching}\nChoose Number? : ')
            if search_idx not in [str(key) for key in new_searching.keys()]:
                continue
            else:
                searching_name = f"'{new_searching[int(search_idx)]}'"
            print()

        syntax = f"SELECT USER.nickname, REVIEW.created_at, REVIEW.overall_rating, REVIEW.cost_rating, REVIEW.delivery_rating, REVIEW.design_rating, REVIEW.durability_rating, REVIEW.COMMENT FROM REVIEW, PRODUCT, USER WHERE PRODUCT.name = {searching_name} AND REVIEW.product_id = PRODUCT.id AND USER.id = REVIEW.user_id ORDER BY REVIEW.created_at DESC;"
        cursor.execute('DROP VIEW IF EXISTS rating_review;')
        cursor.execute(f'CREATE VIEW rating_review AS {syntax}')
        cursor.execute(syntax)
        for row in cursor:
            user_name, date, overall, cost, delivery, design, duration, comment = row
            print(
                f"User : {user_name} / Date : {date}\n\tOverall : {overall}/5, Cost : {cost}/5, Delivery : {delivery}/5, Design : {design}/5, Duration : {duration}/5\n\tComment : {comment}")
        print()

        cursor.execute('SELECT AVG(overall_rating), COUNT(*) FROM rating_review;')
        for row in cursor:
            average_rating, count = row
            print(f"Average : {average_rating} , Count : {count}")

        dividing_ratings = (f"SELECT CASE "
                            f"WHEN overall_rating BETWEEN 0 AND 0.75 THEN '0점대' "
                            f"WHEN overall_rating BETWEEN 1 AND 1.75 THEN '1점대' "
                            f"WHEN overall_rating BETWEEN 2 AND 2.75 THEN '2점대' "
                            f"WHEN overall_rating BETWEEN 3 AND 3.75 THEN '3점대' "
                            f"ELSE '4점대~5점' "
                            f"END AS overall_rating_group, COUNT(*) "
                            f"FROM rating_review GROUP BY overall_rating_group ORDER BY overall_rating_group DESC;")
        cursor.execute(dividing_ratings)
        for row in cursor:
            print(f"Rating Range : {row[0]} , Count : {row[1]}")
        print()

        while 1:
            sort_execution_dict = {0: "나가기(기본값)", 1: "최신순정렬", 2: "시간순정렬", 3: "높은평점순", 4: "낮은평점순"}
            sort_execution = input(f'{sort_execution_dict}\nChoose Sort(Num)? : ')
            if sort_execution == "1":   order_by = "REVIEW.created_at DESC"
            elif sort_execution == "2": order_by = "REVIEW.created_at ASC"
            elif sort_execution == "3": order_by = "REVIEW.overall_rating DESC"
            elif sort_execution == "4": order_by = "REVIEW.overall_rating ASC"
            else: break

            filter_execution_dict = {0: "0점대", 1: "1점대", 2: "2점대", 3: "3점대", 4: "4점대~5점", 5: "전체"}
            filter_execution = input(f"{filter_execution_dict}\nChoose Filter(Num)? : ")
            if filter_execution in ["0", "1", "2", "3"]:
                where = f"AND (REVIEW.overall_rating between {int(filter_execution)} AND {int(filter_execution)}.75)"
            elif filter_execution == "4":
                where = f"AND (REVIEW.overall_rating between 4 AND 5)"
            else:
                where = ""

            syntax = f"SELECT USER.nickname, REVIEW.created_at, REVIEW.overall_rating, REVIEW.cost_rating, REVIEW.delivery_rating, REVIEW.design_rating, REVIEW.durability_rating, REVIEW.COMMENT FROM REVIEW, PRODUCT, USER WHERE PRODUCT.name = {searching_name} AND REVIEW.product_id = PRODUCT.id AND USER.id = REVIEW.user_id {where} ORDER BY {order_by};"
            cursor.execute('DROP VIEW IF EXISTS rating_review;')
            cursor.execute(f'CREATE VIEW rating_review AS {syntax}')
            cursor.execute(syntax)
            for row in cursor:
                user_name, date, overall, cost, delivery, design, duration, comment = row
                print(
                    f"User : {user_name} / Date : {date}\n\tOverall : {overall}/5, Cost : {cost}/5, Delivery : {delivery}/5, Design : {design}/5, Duration : {duration}/5\n\tComment : {comment}")
            print()

            if filter_execution in ["0", "1", "2", "3", "4"]:
                cursor.execute('SELECT COUNT(*) FROM rating_review;')
                for row in cursor: print(f"Count : {row[0]}\n")
            else:
                cursor.execute('SELECT AVG(rating_review.overall_rating), COUNT(*) FROM rating_review;')
                for row in cursor: print(f"Average : {row[0]} , Count : {row[1]}\n")

                cursor.execute(dividing_ratings)
                for row in cursor:
                    print(f"Rating Range : {row[0]} , Count : {row[1]}")
            print()
    cursor.execute('DROP VIEW IF EXISTS rating_review;')

    # TODO: WRITE CODE HERE
    cursor.close()


# TODO: REPLACE THE VALUES OF FOLLOWING VARIABLES
host = os.environ.get('DB_HOST', 'localhost')
user = os.environ.get('DB_USER', 'root')
password = os.environ.get('DB_PASSWORD', '')  # 비밀번호는 환경변수로 입력
directory_in = './Project_dataset/'

requirement1(host=host, user=user, password=password)
requirement2(host=host, user=user, password=password)
requirement3(host=host, user=user, password=password, directory=directory_in)
requirement4(host=host, user=user, password=password)

print('Done!')

requirement5(host=host, user=user, password=password)