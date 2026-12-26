# 口语化英文答案

写给母语是中文的候选人，要求念得顺、听得懂。

## 写法

- 每句不超过 20 个词，一句一个意思。先说结论，再说原因。
- 用常见动词：use、keep、check、lock、retry。不用 leverage、utilize。
- 术语保留英文原名，第一次出现时用几个词解释。
- 约 120–150 词，正好 1 分钟左右。

## 可用的句式

| 用途 | 句式 |
| --- | --- |
| 先给结论 | In short, ... / The main idea is ... |
| 讲原因 | The reason is ... / This matters because ... |
| 举例 | For example, say we have ... |
| 讲取舍 | The trade-off is ... / It costs us ... |
| 说明边界 | I would not use it when ... |
| 不确定时 | I am not sure about the exact number, but the idea is ... |

## 示例：为什么 InnoDB 用 B+ 树

中文：InnoDB 用 B+ 树，主要是为了减少磁盘读取。数据按页存，一页默认 16 KB。内部节点只放键和指针，一页能放很多个，所以树很矮，几千万行一般三四层就够，查一行只要读几页，而且上面几层通常已经在内存里。数据都在叶子节点，叶子之间有链表，所以范围查询和排序很方便，找到起点后顺着读就行。和哈希索引比，哈希查单个值也很快，但是不支持范围查询。代价在写入：如果主键是随机的，新数据会插到中间，容易引起页分裂，所以主键最好是递增的。

English: In short, InnoDB uses a B+ tree to reduce disk reads. Data is stored in pages, 16 KB each by default. An inner page only holds keys and pointers, so one page has room for many of them. That keeps the tree short. Even with tens of millions of rows, it usually has only three or four levels, and the top levels are often in memory already. All the rows are in the leaf pages, and the leaf pages are linked. So for a range query, we find the first row and then read forward. A hash index is also fast for a single value, but it cannot do range queries. The trade-off is on writes. If the primary key is random, new rows go into the middle, and pages may split. That is why an increasing key works better.
