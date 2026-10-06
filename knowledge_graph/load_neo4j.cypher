// AIM composites knowledge graph -> Neo4j (5.x). Copy nodes.csv and relationships.csv into Neo4j's import folder first.
// Not yet run against a live Neo4j instance: check the first LOAD before trusting the rest.
// Faster alternative on an empty database:
//   neo4j-admin database import full --nodes=nodes.csv --relationships=relationships.csv neo4j
// (nodes.csv / relationships.csv already use the id:ID, :LABEL, :START_ID, :END_ID, :TYPE headers that tool expects.)

CREATE CONSTRAINT node_id IF NOT EXISTS FOR (n:Node) REQUIRE n.id IS UNIQUE;

LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS r
CALL { WITH r
  CREATE (n:Node {id: r.`id:ID`, kind: r.`:LABEL`, name: r.name})
  SET n.material_class = r.material_class, n.abbreviation = r.abbreviation, n.trade_grade = r.trade_grade,
      n.matrix_as_reported = r.matrix_as_reported, n.fiber_as_reported = r.fiber_as_reported,
      n.manufacturer_as_reported = r.manufacturer_as_reported, n.category = r.category, n.lane = r.lane,
      n.pdf_filename = r.pdf_filename, n.value = r.value, n.unit = r.unit, n.value_si = toFloat(r.`value_si:float`),
      n.unit_canonical = r.unit_canonical, n.test_condition = r.test_condition, n.status = r.status,
      n.origin = r.origin, n.page = r.page
} IN TRANSACTIONS OF 5000 ROWS;

// one label per kind: Material, Polymer, Fiber, Property, Source, Manufacturer, Category, Measurement
MATCH (n:Node {kind:'Material'}) SET n:Material;
MATCH (n:Node {kind:'Polymer'}) SET n:Polymer;
MATCH (n:Node {kind:'Fiber'}) SET n:Fiber;
MATCH (n:Node {kind:'Property'}) SET n:Property;
MATCH (n:Node {kind:'Source'}) SET n:Source;
MATCH (n:Node {kind:'Manufacturer'}) SET n:Manufacturer;
MATCH (n:Node {kind:'Category'}) SET n:Category;
MATCH (n:Node {kind:'Measurement'}) SET n:Measurement;

// relationships, one pass per type (plain Cypher cannot create a dynamic relationship type)
:auto LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS r WITH r WHERE r.`:TYPE`='HAS_MEASUREMENT' CALL { WITH r MATCH (a:Node {id:r.`:START_ID`}),(b:Node {id:r.`:END_ID`}) CREATE (a)-[:HAS_MEASUREMENT]->(b) } IN TRANSACTIONS OF 5000 ROWS;
:auto LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS r WITH r WHERE r.`:TYPE`='OF_PROPERTY' CALL { WITH r MATCH (a:Node {id:r.`:START_ID`}),(b:Node {id:r.`:END_ID`}) CREATE (a)-[:OF_PROPERTY]->(b) } IN TRANSACTIONS OF 5000 ROWS;
:auto LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS r WITH r WHERE r.`:TYPE`='REPORTED_IN' CALL { WITH r MATCH (a:Node {id:r.`:START_ID`}),(b:Node {id:r.`:END_ID`}) CREATE (a)-[:REPORTED_IN]->(b) } IN TRANSACTIONS OF 5000 ROWS;
LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS r WITH r WHERE r.`:TYPE`='HAS_MATRIX' MATCH (a:Node {id:r.`:START_ID`}),(b:Node {id:r.`:END_ID`}) CREATE (a)-[:HAS_MATRIX]->(b);
LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS r WITH r WHERE r.`:TYPE`='HAS_FIBER' MATCH (a:Node {id:r.`:START_ID`}),(b:Node {id:r.`:END_ID`}) CREATE (a)-[:HAS_FIBER]->(b);
LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS r WITH r WHERE r.`:TYPE`='IS_A' MATCH (a:Node {id:r.`:START_ID`}),(b:Node {id:r.`:END_ID`}) CREATE (a)-[:IS_A]->(b);
LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS r WITH r WHERE r.`:TYPE`='MADE_BY' MATCH (a:Node {id:r.`:START_ID`}),(b:Node {id:r.`:END_ID`}) CREATE (a)-[:MADE_BY]->(b);
LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS r WITH r WHERE r.`:TYPE`='IN_CATEGORY' MATCH (a:Node {id:r.`:START_ID`}),(b:Node {id:r.`:END_ID`}) CREATE (a)-[:IN_CATEGORY]->(b);

// ---- example questions ----
// 1. Verified tensile strength of every carbon fiber / PEEK composite, with its source and page
// MATCH (p:Polymer {name:'PEEK'})<-[:HAS_MATRIX]-(m:Material)-[:HAS_FIBER]->(:Fiber {name:'Carbon fiber'}),
//       (m)-[:HAS_MEASUREMENT]->(x:Measurement {status:'ok'})-[:OF_PROPERTY]->(:Property {name:'Tensile strength'}),
//       (x)-[:REPORTED_IN]->(s:Source)
// RETURN m.name, x.value, x.unit, x.test_condition, s.pdf_filename, x.page ORDER BY x.value_si DESC;
// 2. Which matrix / fiber pairs have the most composites?
// MATCH (p:Polymer)<-[:HAS_MATRIX]-(m:Material)-[:HAS_FIBER]->(f:Fiber) RETURN p.name, f.name, count(m) AS n ORDER BY n DESC LIMIT 25;
// 3. Properties measured in two or more documents for the same material (candidates for conflict checks)
// MATCH (m:Material)-[:HAS_MEASUREMENT]->(x:Measurement {status:'ok'})-[:OF_PROPERTY]->(r:Property), (x)-[:REPORTED_IN]->(s:Source)
// WITH m, r, count(DISTINCT s) AS docs, collect(x.value + ' ' + x.unit) AS vals WHERE docs > 1 RETURN m.name, r.name, docs, vals LIMIT 50;
