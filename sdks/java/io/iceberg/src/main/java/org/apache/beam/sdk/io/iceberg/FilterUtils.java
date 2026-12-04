/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.apache.beam.sdk.io.iceberg;

import static java.time.format.DateTimeFormatter.ISO_LOCAL_DATE;
import static java.time.format.DateTimeFormatter.ISO_LOCAL_TIME;
import static org.apache.beam.sdk.util.Preconditions.checkArgumentNotNull;
import static org.apache.beam.vendor.guava.v32_1_2_jre.com.google.common.base.Preconditions.checkArgument;

import java.math.BigDecimal;
import java.math.BigInteger;
import java.math.RoundingMode;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.LocalTime;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeFormatterBuilder;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.function.BiFunction;
import java.util.stream.Collectors;
import org.apache.beam.sdk.annotations.Internal;
import org.apache.beam.vendor.calcite.v1_40_0.org.apache.calcite.sql.SqlBasicCall;
import org.apache.beam.vendor.calcite.v1_40_0.org.apache.calcite.sql.SqlIdentifier;
import org.apache.beam.vendor.calcite.v1_40_0.org.apache.calcite.sql.SqlKind;
import org.apache.beam.vendor.calcite.v1_40_0.org.apache.calcite.sql.SqlLiteral;
import org.apache.beam.vendor.calcite.v1_40_0.org.apache.calcite.sql.SqlNode;
import org.apache.beam.vendor.calcite.v1_40_0.org.apache.calcite.sql.SqlNodeList;
import org.apache.beam.vendor.calcite.v1_40_0.org.apache.calcite.sql.SqlOperator;
import org.apache.beam.vendor.calcite.v1_40_0.org.apache.calcite.sql.parser.SqlParseException;
import org.apache.beam.vendor.calcite.v1_40_0.org.apache.calcite.sql.parser.SqlParser;
import org.apache.beam.vendor.calcite.v1_40_0.org.apache.calcite.sql.type.SqlTypeName;
import org.apache.beam.vendor.calcite.v1_40_0.org.apache.calcite.util.DateString;
import org.apache.beam.vendor.calcite.v1_40_0.org.apache.calcite.util.TimeString;
import org.apache.beam.vendor.calcite.v1_40_0.org.apache.calcite.util.TimestampString;
import org.apache.beam.vendor.guava.v32_1_2_jre.com.google.common.base.Preconditions;
import org.apache.beam.vendor.guava.v32_1_2_jre.com.google.common.collect.ImmutableMap;
import org.apache.iceberg.Schema;
import org.apache.iceberg.expressions.Expression;
import org.apache.iceberg.expressions.Expression.Operation;
import org.apache.iceberg.expressions.Expressions;
import org.apache.iceberg.types.Type;
import org.apache.iceberg.types.Type.TypeID;
import org.apache.iceberg.types.Types;
import org.apache.iceberg.util.DateTimeUtil;
import org.apache.iceberg.util.NaNUtil;
import org.checkerframework.checker.nullness.qual.Nullable;

/**
 * Utilities that convert between a SQL filter expression and an Iceberg {@link Expression}. Uses
 * Apache Calcite semantics.
 */
@Internal
public class FilterUtils {
  static final Map<SqlKind, Operation> FILTERS =
      ImmutableMap.<SqlKind, Operation>builder()
          .put(SqlKind.IS_NULL, Operation.IS_NULL)
          .put(SqlKind.IS_NOT_NULL, Operation.NOT_NULL)
          .put(SqlKind.LESS_THAN, Operation.LT)
          .put(SqlKind.LESS_THAN_OR_EQUAL, Operation.LT_EQ)
          .put(SqlKind.GREATER_THAN, Operation.GT)
          .put(SqlKind.GREATER_THAN_OR_EQUAL, Operation.GT_EQ)
          .put(SqlKind.EQUALS, Operation.EQ)
          .put(SqlKind.NOT_EQUALS, Operation.NOT_EQ)
          .put(SqlKind.IN, Operation.IN)
          .put(SqlKind.NOT_IN, Operation.NOT_IN)
          .put(SqlKind.AND, Operation.AND)
          .put(SqlKind.OR, Operation.OR)
          .build();

  public static final Set<SqlKind> SUPPORTED_OPS = FILTERS.keySet();

  /**
   * Parses a SQL filter expression string and returns a set of all field names referenced within
   * it.
   */
  static Set<String> getReferencedFieldNames(@Nullable String filter) {
    if (filter == null || filter.trim().isEmpty()) {
      return new HashSet<>();
    }

    SqlParser parser = SqlParser.create(filter);
    try {
      SqlNode expression = parser.parseExpression();
      Set<String> fieldNames = new HashSet<>();
      extractFieldNames(expression, fieldNames);
      return fieldNames;
    } catch (Exception exception) {
      throw new RuntimeException(
          String.format("Encountered an error when parsing filter: '%s'", filter), exception);
    }
  }

  private static void extractFieldNames(SqlNode node, Set<String> fieldNames) {
    if (node instanceof SqlIdentifier) {
      fieldNames.add(getFieldName((SqlIdentifier) node));
    } else if (node instanceof SqlBasicCall) {
      // recursively check operands
      SqlBasicCall call = (SqlBasicCall) node;
      for (SqlNode operand : call.getOperandList()) {
        extractFieldNames(operand, fieldNames);
      }
    } else if (node instanceof SqlNodeList) {
      // For IN clauses, the right-hand side is a SqlNodeList, so iterate through its elements
      SqlNodeList nodeList = (SqlNodeList) node;
      for (SqlNode element : nodeList.getList()) {
        if (element != null) {
          extractFieldNames(element, fieldNames);
        }
      }
    }
    // SqlLiteral nodes do not contain field names, so we can ignore them.
  }

  /**
   * parses a SQL filter expression string into an Iceberg {@link Expression} that can be used for
   * data pruning.
   */
  static Expression convert(@Nullable String filter, Schema schema) {
    if (filter == null) {
      return Expressions.alwaysTrue();
    }

    SqlParser parser = SqlParser.create(filter);
    try {
      SqlNode expression = parser.parseExpression();
      return convert(expression, schema);
    } catch (Exception exception) {
      throw new RuntimeException(
          String.format("Encountered an error when parsing filter: '%s'", filter), exception);
    }
  }

  private static Expression convert(SqlNode expression, Schema schema) throws SqlParseException {
    if (expression instanceof SqlIdentifier) {
      String fieldName = getFieldName((SqlIdentifier) expression);
      Types.NestedField field = schema.caseInsensitiveFindField(fieldName);
      if (field.type().equals(Types.BooleanType.get())) {
        return Expressions.equal(field.name(), true);
      }
    }
    checkArgument(
        expression instanceof SqlBasicCall,
        String.format(
            "Expected SqlBasicCall, got %s: %s", expression.getClass().getName(), expression));
    SqlBasicCall call = (SqlBasicCall) expression;

    SqlOperator op = call.getOperator();
    SqlKind kind = op.getKind();

    Operation operation =
        checkArgumentNotNull(
            FILTERS.get(kind),
            "Unable to convert SQL operation '%s' in Iceberg expression: %s",
            kind,
            expression.toString());

    switch (operation) {
      case IS_NULL:
        return Expressions.isNull(getOnlyChildName(call));
      case NOT_NULL:
        return Expressions.notNull(getOnlyChildName(call));
      case LT:
        return convertFieldAndLiteral(
            operation, Expressions::lessThan, Expressions::greaterThan, call, schema);
      case LT_EQ:
        return convertFieldAndLiteral(
            operation, Expressions::lessThanOrEqual, Expressions::greaterThanOrEqual, call, schema);
      case GT:
        return convertFieldAndLiteral(
            operation, Expressions::greaterThan, Expressions::lessThan, call, schema);
      case GT_EQ:
        return convertFieldAndLiteral(
            operation, Expressions::greaterThanOrEqual, Expressions::lessThanOrEqual, call, schema);
      case EQ:
        return convertFieldAndLiteral(
            operation,
            (ref, lit) -> {
              if (lit == null) {
                return Expressions.isNull(ref);
              } else if (NaNUtil.isNaN(lit)) {
                return Expressions.isNaN(ref);
              } else {
                return Expressions.equal(ref, lit);
              }
            },
            call,
            schema);
      case NOT_EQ:
        return convertFieldAndLiteral(
            operation,
            (ref, lit) -> {
              if (lit == null) {
                return Expressions.notNull(ref);
              } else if (NaNUtil.isNaN(lit)) {
                return Expressions.notNaN(ref);
              } else {
                return Expressions.notEqual(ref, lit);
              }
            },
            call,
            schema);
      case IN:
        return convertFieldInLiteral(Operation.IN, call, schema);
      case NOT_IN:
        return convertFieldInLiteral(Operation.NOT_IN, call, schema);
      case AND:
        return convertLogicalExpr(Expressions::and, call, schema);
      case OR:
        return convertLogicalExpr(Expressions::or, call, schema);
      default:
        throw new IllegalArgumentException(
            String.format("Unsupported operation '%s' in filter expression: %s", operation, call));
    }
  }

  private static String getOnlyChildName(SqlBasicCall call) {
    checkArgument(
        call.operandCount() == 1,
        "Expected only 1 operand but got %s in filter: %s",
        call.getOperandList(),
        call.toString());
    SqlNode ref = call.operand(0);
    Preconditions.checkState(
        ref instanceof SqlIdentifier, "Expected operand '%s' to be a reference.", ref);
    return getFieldName((SqlIdentifier) ref);
  }

  private static String getFieldName(SqlIdentifier identifier) {
    if (identifier.isSimple()) {
      return identifier.getSimple();
    }
    return String.join(".", identifier.names);
  }

  private static SqlNode getLeftChild(SqlBasicCall call) {
    checkArgument(
        call.operandCount() == 2,
        "Expected 2 operands but got %s in filter: %s",
        call.getOperandList(),
        call.toString());
    return call.operand(0);
  }

  private static SqlNode getRightChild(SqlBasicCall call) {
    checkArgument(
        call.operandCount() == 2,
        "Expected 2 operands but got %s in filter: %s",
        call.getOperandList(),
        call.toString());
    return call.operand(1);
  }

  private static Expression convertLogicalExpr(
      BiFunction<Expression, Expression, Expression> expr, SqlBasicCall call, Schema schema)
      throws SqlParseException {
    SqlNode left = getLeftChild(call);
    SqlNode right = getRightChild(call);
    return expr.apply(convert(left, schema), convert(right, schema));
  }

  private static Expression convertFieldInLiteral(Operation op, SqlBasicCall call, Schema schema) {
    checkArgument(
        call.operandCount() == 2,
        "Expected only 2 operands but got %s: %s",
        call.operandCount(),
        call);
    SqlNode term = call.operand(0);
    SqlNode value = call.operand(1);
    checkArgument(
        term instanceof SqlIdentifier,
        "Expected left hand side to be a field identifier but got " + term.getClass());
    checkArgument(
        value instanceof SqlNodeList,
        "Expected right hand side to be a list but got " + value.getClass());
    String caseInsensitiveName = getFieldName((SqlIdentifier) term);
    Types.NestedField field = schema.caseInsensitiveFindField(caseInsensitiveName);
    String name = schema.findColumnName(field.fieldId());
    Type type = field.type();
    List<SqlNode> list =
        ((SqlNodeList) value)
            .getList().stream().filter(Objects::nonNull).collect(Collectors.toList());
    checkArgument(list.stream().allMatch(o -> o instanceof SqlLiteral));
    List<Object> values =
        list.stream()
            .map(o -> convertLiteral((SqlLiteral) o, name, type.typeId()))
            .collect(Collectors.toList());
    if (type.typeId() == TypeID.DECIMAL) {
      values = decimalsInColumn(values, (Types.DecimalType) type);
      if (values.isEmpty()) {
        // no value of the column is in the list
        return op == Operation.IN ? Expressions.alwaysFalse() : Expressions.alwaysTrue();
      }
    }
    return op == Operation.IN ? Expressions.in(name, values) : Expressions.notIn(name, values);
  }

  private static Expression convertFieldAndLiteral(
      Operation operation,
      BiFunction<String, Object, Expression> expr,
      SqlBasicCall call,
      Schema schema) {
    return convertFieldAndLiteral(operation, expr, expr, call, schema);
  }

  private static Expression convertFieldAndLiteral(
      Operation operation,
      BiFunction<String, Object, Expression> convertLR,
      BiFunction<String, Object, Expression> convertRL,
      SqlBasicCall call,
      Schema schema) {
    SqlNode left = getLeftChild(call);
    SqlNode right = getRightChild(call);
    if (left instanceof SqlIdentifier && right instanceof SqlLiteral) {
      String caseInsensitiveName = getFieldName((SqlIdentifier) left);
      Types.NestedField field = schema.caseInsensitiveFindField(caseInsensitiveName);
      String name = schema.findColumnName(field.fieldId());
      Type type = field.type();
      Object value = convertLiteral((SqlLiteral) right, name, type.typeId());
      if (type.typeId() == TypeID.DECIMAL) {
        return convertDecimalComparison(
            operation, convertLR, name, (Types.DecimalType) type, (BigDecimal) value);
      }
      return convertLR.apply(name, value);
    } else if (left instanceof SqlLiteral && right instanceof SqlIdentifier) {
      String caseInsensitiveName = getFieldName((SqlIdentifier) right);
      Types.NestedField field = schema.caseInsensitiveFindField(caseInsensitiveName);
      String name = schema.findColumnName(field.fieldId());
      Type type = field.type();
      Object value = convertLiteral((SqlLiteral) left, name, type.typeId());
      if (type.typeId() == TypeID.DECIMAL) {
        return convertDecimalComparison(
            operation.flipLR(), convertRL, name, (Types.DecimalType) type, (BigDecimal) value);
      }
      return convertRL.apply(name, value);
    } else {
      throw new IllegalArgumentException("Unsupported operands for expression: " + call);
    }
  }

  private static Object convertLiteral(SqlLiteral literal, String field, TypeID type) {
    SqlTypeName typeName = literal.getTypeName();
    switch (type) {
      case BOOLEAN:
        return literal.getValueAs(Boolean.class);
      case INTEGER:
        return literal.getValueAs(Integer.class);
      case LONG:
        return literal.getValueAs(Long.class);
      case FLOAT:
        return literal.getValueAs(Float.class);
      case DOUBLE:
        return literal.getValueAs(Double.class);
      case DECIMAL:
        return literal.getValueAs(BigDecimal.class);
      case STRING:
        return literal.getValueAs(String.class);
      case DATE:
        LocalDate date;
        if (SqlTypeName.STRING_TYPES.contains(typeName) || SqlTypeName.UNKNOWN.equals(typeName)) {
          date = LocalDate.parse(literal.getValueAs(String.class));
        } else if (SqlTypeName.DATE.equals(typeName)) {
          DateString dateValue = literal.getValueAs(DateString.class);
          date = LocalDate.parse(dateValue.toString());
        } else {
          throw new IllegalArgumentException("Unexpected date type: " + literal.getTypeName());
        }
        return DateTimeUtil.daysFromDate(date);
      case TIME:
        LocalTime time;
        if (SqlTypeName.STRING_TYPES.contains(typeName) || SqlTypeName.UNKNOWN.equals(typeName)) {
          time = LocalTime.parse(literal.getValueAs(String.class));
        } else if (SqlTypeName.TIME.equals(typeName)) {
          TimeString timeString = literal.getValueAs(TimeString.class);
          time = LocalTime.parse(timeString.toString());
        } else {
          throw new IllegalArgumentException("Unexpected date type: " + literal.getTypeName());
        }
        return DateTimeUtil.microsFromTime(time);
      case TIMESTAMP:
        LocalDateTime datetime;
        if (SqlTypeName.STRING_TYPES.contains(typeName) || SqlTypeName.UNKNOWN.equals(typeName)) {
          String value = literal.getValueAs(String.class);
          datetime = getLocalDateTime(value);
        } else if (SqlTypeName.DATE.equals(typeName)) {
          DateString dateString = literal.getValueAs(DateString.class);
          datetime = LocalDateTime.of(LocalDate.parse(dateString.toString()), LocalTime.MIN);
        } else if (SqlTypeName.TIMESTAMP.equals(typeName)) {
          TimestampString timestampString = literal.getValueAs(TimestampString.class);
          datetime = getLocalDateTime(timestampString.toString());
        } else {
          throw new IllegalArgumentException("Unexpected timestamp type: " + literal.getTypeName());
        }
        return DateTimeUtil.microsFromTimestamp(datetime);
      default:
        throw new IllegalArgumentException(
            String.format("Unsupported filter type in field '%s': %s", field, type));
    }
  }

  /**
   * Where a decimal literal falls among the values of a decimal column. Iceberg expects decimal
   * literals at the column's scale: IN sets use BigDecimal.equals, bucket and truncate work on the
   * unscaled value, and CDC serialization rejects other scales. So a literal is brought to the
   * column's scale, or the predicate is replaced by one that matches the same rows, null rows
   * included.
   */
  private enum DecimalFit {
    /** Equal to a value of the column. */
    EXACT,
    /** Between two neighbouring values of the column. */
    BETWEEN_VALUES,
    /** Above or below every value of the column. */
    OUT_OF_RANGE
  }

  private static DecimalFit fitToColumn(BigDecimal value, Types.DecimalType type) {
    BigDecimal largest =
        new BigDecimal(BigInteger.TEN.pow(type.precision()).subtract(BigInteger.ONE), type.scale());
    // compareTo compares exponents first, so a literal such as 1E+1000000 is never expanded
    if (value.abs().compareTo(largest) > 0) {
      return DecimalFit.OUT_OF_RANGE;
    }
    if (value.stripTrailingZeros().scale() <= type.scale()) {
      return DecimalFit.EXACT;
    }
    return DecimalFit.BETWEEN_VALUES;
  }

  /** {@code operation} has the column on its left. */
  private static Expression convertDecimalComparison(
      Operation operation,
      BiFunction<String, Object, Expression> convert,
      String name,
      Types.DecimalType type,
      BigDecimal value) {
    DecimalFit fit = fitToColumn(value, type);
    if (fit == DecimalFit.OUT_OF_RANGE) {
      return compareOutOfRange(operation, name, value.signum() > 0);
    }
    if (fit == DecimalFit.BETWEEN_VALUES) {
      return compareBetweenValues(operation, convert, name, value, type.scale());
    }
    return convert.apply(name, value.setScale(type.scale(), RoundingMode.UNNECESSARY));
  }

  private static Expression compareBetweenValues(
      Operation operation,
      BiFunction<String, Object, Expression> convert,
      String name,
      BigDecimal value,
      int scale) {
    switch (operation) {
      case GT:
      case LT_EQ:
        return convert.apply(name, value.setScale(scale, RoundingMode.FLOOR));
      case GT_EQ:
      case LT:
        return convert.apply(name, value.setScale(scale, RoundingMode.CEILING));
      case EQ:
        return Expressions.alwaysFalse();
      case NOT_EQ:
        // notEqual is true on null too
        return Expressions.alwaysTrue();
      default:
        throw new IllegalArgumentException("Unexpected comparison: " + operation);
    }
  }

  private static Expression compareOutOfRange(
      Operation operation, String name, boolean aboveRange) {
    switch (operation) {
      case LT:
      case LT_EQ:
        // isNull rather than alwaysFalse: lessThan is true on null
        return aboveRange ? Expressions.alwaysTrue() : Expressions.isNull(name);
      case GT:
      case GT_EQ:
        // notNull rather than alwaysTrue: greaterThan is false on null
        return aboveRange ? Expressions.alwaysFalse() : Expressions.notNull(name);
      case EQ:
        return Expressions.alwaysFalse();
      case NOT_EQ:
        // notEqual is true on null too
        return Expressions.alwaysTrue();
      default:
        throw new IllegalArgumentException("Unexpected comparison: " + operation);
    }
  }

  /** The literals that equal a value of the column, at the column's scale. */
  private static List<Object> decimalsInColumn(List<Object> literals, Types.DecimalType type) {
    List<Object> inColumn = new ArrayList<>();
    for (Object literal : literals) {
      BigDecimal value = (BigDecimal) literal;
      if (fitToColumn(value, type) == DecimalFit.EXACT) {
        inColumn.add(value.setScale(type.scale(), RoundingMode.UNNECESSARY));
      }
    }
    return inColumn;
  }

  private static LocalDateTime getLocalDateTime(String value) {
    LocalDateTime datetime;
    for (DateTimeFormatter formatter : DATE_TIME_FORMATTERS) {
      try {
        datetime = LocalDateTime.parse(value, formatter);
        return datetime;
      } catch (DateTimeParseException ignored) {
        // Ignore and try the next formatter.
      }
    }
    return LocalDateTime.of(LocalDate.parse(value), LocalTime.MIN);
  }

  private static final List<DateTimeFormatter> DATE_TIME_FORMATTERS =
      Arrays.asList(
          DateTimeFormatter.ISO_LOCAL_DATE_TIME, // e.g., 2023-10-26T10:30:00[.SSSSSSSSS]
          new DateTimeFormatterBuilder()
              .parseCaseInsensitive()
              .append(ISO_LOCAL_DATE)
              .appendLiteral(' ')
              .append(ISO_LOCAL_TIME)
              .toFormatter(), // e.g. 2023-10-26 10:30:00[.SSSSSSSSS]
          ISO_LOCAL_DATE // For cases where you only have a date, then combine with a default time
          );
}
